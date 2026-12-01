"""The measurement loop shared by steps 1-4, and the PyTorch pre/post-processing used by steps 1-3.

A runner has: pre(img) -> x, enc(x) -> feats, dec(feats, coords, labels, single_mask) -> logits [B,1,256,256],
post(logits, h, w) -> binary mask [B,h,w] on the GPU, sync(), to_host(mask) -> numpy bool [h,w].

Per image: pre -> encoder once -> for every instance a box prompt and a point prompt through decoder + post,
reusing the image embedding (what both official predictors do). Timing is wall clock with a device sync after
every phase. End-to-end = pre + encoder + decoder + post for the first prompt of the image, from the decoded
uint8 image in host memory to the binary mask at the original resolution in GPU memory.
Quality (IoU) is computed in repetition 0 only, outside the timed region; the masks do not change between
repetitions.
"""
import time

import numpy as np

import common as C

KINDS = ("box", "point")


def torch_pre(img, device="cuda"):
    """uint8 HWC RGB in host memory -> normalised [1,3,1024,1024] float32 on the GPU. Same maths as
    SAM2Transforms (ToTensor, Resize, Normalize) and EfficientSam.preprocess: bilinear, half-pixel centres;
    COCO images are at most 640 px so this is always an upscale and antialiasing does not apply."""
    import torch
    import torch.nn.functional as F
    t = torch.from_numpy(img).to(device, non_blocking=False).permute(2, 0, 1)[None].float().div_(255.0)
    t = F.interpolate(t, (C.IMG_SIZE, C.IMG_SIZE), mode="bilinear", align_corners=False)
    mean = torch.tensor(C.MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(C.STD, device=device).view(1, 3, 1, 1)
    return (t - mean) / std


def torch_post(logits, h, w, mode):
    import torch.nn.functional as F
    return F.interpolate(logits.float(), (h, w), mode=mode, align_corners=False)[:, 0] > 0


def run(runner, meta, data, reps=C.REPEATS, tegra=None, save_ref=False):
    """Times the full set `reps` times, writes one result row per repetition and returns the rows."""
    model = meta["model"]
    fam = C.MODELS[model]["family"]
    ref = C.RefMasks(model)
    ref_out = {}
    rows = []

    def one_image(ii, item, rep, timed):
        rec = {"pre": None, "enc": None, "dec": [], "post": [], "e2e": None, "dec_box": [], "dec_point": [], "cc": []}
        q = {"box": [], "point": [], "ref_box": [], "ref_point": [], "cc_ok": []}
        h, w = item["h"], item["w"]
        t0 = time.perf_counter()
        x = runner.pre(item["img"])
        runner.sync()
        t1 = time.perf_counter()
        feats = runner.enc(x)
        runner.sync()
        t2 = time.perf_counter()
        rec["pre"], rec["enc"] = (t1 - t0) * 1e3, (t2 - t1) * 1e3
        first = True
        for ai, inst in enumerate(item["instances"]):
            for kind in KINDS:
                p = C.prompts_for(inst)[kind]
                coords, labels = C.pack_prompt(fam, p, h, w)
                single = 1.0 if kind == "box" else 0.0
                ta = time.perf_counter()
                logits = runner.dec(feats, coords[None], labels[None], [single])
                runner.sync()
                tb = time.perf_counter()
                mask = runner.post(logits, h, w)
                runner.sync()
                tc = time.perf_counter()
                rec["dec"].append((tb - ta) * 1e3)
                rec["dec_" + kind].append((tb - ta) * 1e3)
                rec["post"].append((tc - tb) * 1e3)
                if first:
                    rec["e2e"] = (tc - t0) * 1e3
                    first = False
                if hasattr(runner, "cc"):           # connected components of the mask (steps 4+)
                    runner.cc(h, w)
                    runner.sync()
                    rec["cc"].append((time.perf_counter() - tc) * 1e3)
                    if rep == 0 and timed:
                        q["cc_ok"].append(_check_cc(runner, mask, inst))
                if rep == 0 and timed:
                    m = runner.to_host(mask)
                    q[kind].append(C.iou(m, inst["gt"]))
                    r = ref.get(ii, ai, kind, (h, w))
                    if r is not None:
                        q["ref_" + kind].append(C.iou(m, r))
                    if save_ref:
                        ref_out[C.RefMasks.key(ii, ai, kind)] = m
        return rec, q

    for ii in range(min(C.WARMUP_IMAGES, len(data))):
        one_image(ii, data[ii], -1, False)
    for rep in range(reps):
        t_start = time.time()
        recs, qs = [], {"box": [], "point": [], "ref_box": [], "ref_point": [], "cc_ok": []}
        for ii, item in enumerate(data):
            rec, q = one_image(ii, item, rep, True)
            recs.append(rec)
            for k in qs:
                qs[k] += q[k]
        t_end = time.time()
        row = {**meta, "rep": rep, "images": len(data), "prompts": sum(len(r["dec"]) for r in recs),
               "pre_ms": _m([r["pre"] for r in recs]), "enc_ms": _m([r["enc"] for r in recs]),
               "dec_ms": _m(sum((r["dec"] for r in recs), [])),
               "dec_box_ms": _m(sum((r["dec_box"] for r in recs), [])),
               "dec_point_ms": _m(sum((r["dec_point"] for r in recs), [])),
               "post_ms": _m(sum((r["post"] for r in recs), [])), "e2e_ms": _m([r["e2e"] for r in recs]),
               "cc_ms": _m(sum((r["cc"] for r in recs), [])),
               "wall_s": round(t_end - t_start, 2)}
        if rep == 0:
            row.update(_quality(qs))
            if qs["cc_ok"]:
                row["cc_stats_match_pct"] = round(100 * float(np.mean(qs["cc_ok"])), 2)
        if tegra is not None:
            row.update(tegra.window_t(t_start, t_end))
        C.write_result(row)
        rows.append(row)
    if save_ref:
        C.RefMasks.save(model, ref_out)
    return rows


def _check_cc(runner, mask, inst):
    """GPU area, bounding box, component count and largest component against OpenCV on the same mask."""
    import cv2
    m = runner.to_host(mask)
    st = runner.stats_host(1)[0]
    n, lab, cst, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    ys, xs = np.nonzero(m)
    exp = [int(m.sum()), int(xs.min()) if len(xs) else 0x7FFFFFFF, int(ys.min()) if len(ys) else 0x7FFFFFFF,
           int(xs.max()) if len(xs) else -1, int(ys.max()) if len(ys) else -1, n - 1,
           int(cst[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0]
    return [int(v) for v in st[:7]] == exp


def _m(xs):
    v = C.median(xs)
    return round(v, 3) if v is not None else None


def _quality(qs):
    out = {}
    for k in ("box", "point"):
        if qs[k]:
            out[f"miou_gt_{k}"] = round(100 * float(np.mean(qs[k])), 2)
        if qs["ref_" + k]:
            out[f"miou_ref_{k}"] = round(100 * float(np.mean(qs["ref_" + k])), 2)
    if qs["box"] and qs["point"]:
        out["miou_gt"] = round(100 * float(np.mean(qs["box"] + qs["point"])), 2)
    if qs["ref_box"] and qs["ref_point"]:
        out["miou_ref"] = round(100 * float(np.mean(qs["ref_box"] + qs["ref_point"])), 2)
    return out


def summary(rows, meta, tegra, extra=None):
    """One summary line: medians of the per-repetition rows, memory, and anything step-specific."""
    keys = ["pre_ms", "enc_ms", "dec_ms", "dec_box_ms", "dec_point_ms", "post_ms", "cc_ms", "e2e_ms", "gpu_util_pct",
            "power_in_w", "power_cpu_gpu_w"]
    s = {**meta, "type": "summary", "status": "ok"}
    for k in keys:
        s[k] = _m([r.get(k) for r in rows])
    for k, v in rows[0].items():
        if k.startswith("miou") or k.startswith("cc_stats"):
            s[k] = v
    s.update(tegra.summary())
    s["max_rss_mb"] = C.max_rss_mb()
    s.update(extra or {})
    C.write_result(s)
    return s
