"""Step 5: interactive clicking. The encoder runs once per image and its output stays cached on the GPU; every
click only runs prompt upload + decoder + mask upscale + connected components.

Click simulation (standard interactive-segmentation protocol): click 1 is the GT interior point; each next click
goes to the point farthest from the border of the largest error region (positive if the region is missed
object, negative if it is false background). Clicks 2+ use single-mask output and, for SAM 2, the previous
low-resolution logits as mask input (as in the SAM 2 image-predictor example). The simulator runs on the CPU
outside the timed region.

Variant "re-encode" runs pre-processing + encoder again on every click, which is what a pipeline without the
embedding cache would pay per click.
Usage: python s5_interactive.py --model sam2.1-tiny [--graph]
"""
import argparse
import time

import cupy as cp
import cv2
import numpy as np
import tensorrt as trt

import common as C
from gpu_pipeline import GpuPipeline

CLICKS = 3


def next_click(pred, gt):
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(pred, ~gt)
    best = None
    for err, label in ((fn, 1), (fp, 0)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(err.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = st[k, cv2.CC_STAT_AREA]
        if best is None or area > best[0]:
            best = (area, lab == k, label)
    if best is None:
        return None
    region = np.pad(best[1].astype(np.uint8), 1)
    dt = cv2.distanceTransform(region, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return (int(x), int(y), best[2])


class Clicker:
    def __init__(self, p, graph=False):
        self.p = p
        self.graph = graph
        self.graphs = {}
        self.captures = 0

    def click(self, coords, labels, single, use_prev):
        """One click: upload prompt, (SAM 2) previous logits -> mask input, decoder, upscale, CC.
        The logits -> mask-input copy runs before the graph, so the warm-up run that precedes a capture cannot
        overwrite the previous click's logits."""
        p = self.p
        b, n = labels.shape
        p.set_prompts(coords, labels, [single], has_mask=[1.0 if use_prev else 0.0])
        if use_prev and p.fam == "sam2":
            with p.stream:
                cp.clip(p.logits[:1], -32.0, 32.0, out=p.mask_input[:1])
        key = (n, p.h, p.w)
        if not self.graph:
            self._body()
            return
        g = self.graphs.get(key)
        if g is None:
            self._body()                  # first run with this shape outside capture (TensorRT needs it)
            p.sync()
            p.stream.begin_capture()
            self._body()
            g = self.graphs[key] = p.stream.end_capture()
            p.sync()
            self.captures += 1
        g.launch(p.stream)

    def _body(self):
        p = self.p
        p.dec_run()
        p.post_run(1)
        p.cc()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--enc", default="fp16")
    ap.add_argument("--dec", default="fp16")
    ap.add_argument("--graph", action="store_true", help="replay each click as one CUDA graph (step 6)")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    p = GpuPipeline(a.model, a.enc, a.dec)
    ck = Clicker(p, graph=a.graph)
    fam = p.fam
    step = "6_graphs" if a.graph else "5_interactive"
    variants = ["cached"] if a.graph else ["cached", "re-encode"]
    all_rows = []
    for variant in variants:
        meta = {"step": step, "runtime": f"TensorRT {trt.__version__} + CUDA kernels", "model": a.model,
                "prec": f"enc {a.enc} / dec {a.dec}", "variant": variant + (" + CUDA graph" if a.graph else "")}

        def one_pass(rep, items, record):
            lat, lat1, lat2, enc_ms = [], [], [], []
            ious = [[] for _ in range(CLICKS)]
            for ii, item in enumerate(items):
                h, w = item["h"], item["w"]
                t0 = time.perf_counter()
                p.pre(item["img"])
                p.enc()
                p.sync()
                enc_ms.append((time.perf_counter() - t0) * 1e3)
                for inst in item["instances"]:
                    clicks = [(inst["point"][0], inst["point"][1], 1)]
                    for c in range(CLICKS):
                        coords, labels = C.pack_prompt(fam, {"box": None, "points": clicks}, h, w)
                        ta = time.perf_counter()
                        if variant == "re-encode":
                            p.pre(item["img"])
                            p.enc()
                        ck.click(coords[None], labels[None], 1.0 if c > 0 else 0.0, use_prev=(c > 0 and fam == "sam2"))
                        p.sync()
                        dt = (time.perf_counter() - ta) * 1e3
                        lat.append(dt)
                        (lat1 if c == 0 else lat2).append(dt)
                        pred = p.to_host(None)
                        if record:
                            ious[c].append(C.iou(pred, inst["gt"]))
                        nxt = next_click(pred, inst["gt"])
                        if nxt is None:            # perfect mask: repeat the last click so the count stays fixed
                            nxt = clicks[-1]
                        clicks = clicks + [nxt]
            return lat, lat1, lat2, enc_ms, ious

        one_pass(-1, data[: C.WARMUP_IMAGES], False)
        rows = []
        for rep in range(C.REPEATS):
            t_s = time.time()
            lat, lat1, lat2, enc_ms, ious = one_pass(rep, data, rep == 0)
            t_e = time.time()
            row = {**meta, "rep": rep, "clicks": len(lat), "click_ms": round(C.median(lat), 3),
                   "click1_ms": round(C.median(lat1), 3), "click2plus_ms": round(C.median(lat2), 3),
                   "click_p90_ms": round(float(np.percentile(lat, 90)), 3),
                   "enc_ms": round(C.median(enc_ms), 3), "wall_s": round(t_e - t_s, 2), **tg.window_t(t_s, t_e)}
            if rep == 0:
                for c in range(CLICKS):
                    row[f"miou_click{c + 1}"] = round(100 * float(np.mean(ious[c])), 2)
            C.write_result(row)
            rows.append(row)
        s = {**meta, "type": "summary", "status": "ok"}
        for k in ("click_ms", "click1_ms", "click2plus_ms", "click_p90_ms", "enc_ms", "gpu_util_pct", "power_in_w",
                  "power_cpu_gpu_w"):
            s[k] = round(C.median([r.get(k) for r in rows]), 3)
        s.update({k: v for k, v in rows[0].items() if k.startswith("miou")})
        s.update(tg.summary())
        s["max_rss_mb"] = C.max_rss_mb()
        if a.graph:
            s["graphs_captured"] = len(ck.graphs)
        C.write_result(s)
        all_rows += rows
    tg.close()


if __name__ == "__main__":
    main()
