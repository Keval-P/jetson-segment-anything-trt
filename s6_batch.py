"""Step 6b: several prompts per decoder call, with and without a CUDA graph.

For batch size B, every image gets B one-click point prompts (its instance points, repeated in turn when the
image has fewer than B instances; the decoder does the full work for every row). One call = prompt upload +
decoder for B prompts + mask upscale of all B masks. Reported: ms per call and ms per prompt, and the IoU of
every batched mask against the same prompt decoded alone (B = 1), which checks that batching changes nothing.
Usage: python s6_batch.py --model sam2.1-tiny
"""
import argparse
import time

import numpy as np
import tensorrt as trt

import common as C
from gpu_pipeline import GpuPipeline

BATCHES = [1, 2, 4, 8, 16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--enc", default="fp16")
    ap.add_argument("--dec", default="fp16")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    p = GpuPipeline(a.model, a.enc, a.dec)
    fam = p.fam
    graphs = {}

    def prompts(item, b):
        pts = [C.pack_prompt(fam, C.prompts_for(inst)["point"], item["h"], item["w"]) for inst in item["instances"]]
        sel = [pts[i % len(pts)] for i in range(b)]
        return np.stack([s[0] for s in sel]), np.stack([s[1] for s in sel])

    def call(item, b, graph):
        coords, labels = prompts(item, b)
        p.set_prompts(coords, labels, [0.0] * b)
        if not graph:
            p.dec_run()
            p.post_run(b)
            return
        key = (b, labels.shape[1], p.h, p.w)
        g = graphs.get(key)
        if g is None:
            p.dec_run()
            p.post_run(b)
            p.sync()
            p.stream.begin_capture()
            p.dec_run()
            p.post_run(b)
            g = graphs[key] = p.stream.end_capture()
            p.sync()
        g.launch(p.stream)

    single_masks = {}
    for graph in (False, True):
        for b in BATCHES:
            meta = {"step": "6_batch", "runtime": f"TensorRT {trt.__version__} + CUDA kernels", "model": a.model,
                    "prec": f"enc {a.enc} / dec {a.dec}", "variant": f"B={b}" + (" + CUDA graph" if graph else ""),
                    "batch": b, "graph": graph}
            rows = []
            for rep in range(-1, C.REPEATS):
                items = data[: C.WARMUP_IMAGES] if rep < 0 else data
                per_call, ious = [], []
                t_s = time.time()
                for ii, item in enumerate(items):
                    p.pre(item["img"])
                    p.enc()
                    p.sync()
                    ta = time.perf_counter()
                    call(item, b, graph)
                    p.sync()
                    per_call.append((time.perf_counter() - ta) * 1e3)
                    if rep == 0:
                        n_unique = min(b, len(item["instances"]))
                        for i in range(n_unique):
                            m = p.to_host(None, i)
                            if b == 1 and not graph:
                                single_masks[(ii, i)] = m
                        if b == 1 and not graph:     # reference: every instance decoded alone
                            for i in range(1, len(item["instances"])):
                                coords, labels = C.pack_prompt(fam, C.prompts_for(item["instances"][i])["point"],
                                                               item["h"], item["w"])
                                p.set_prompts(coords[None], labels[None], [0.0])
                                p.dec_run()
                                p.post_run(1)
                                single_masks[(ii, i)] = p.to_host(None, 0)
                        else:
                            # re-run the batched call: the single-prompt decode above overwrote the buffers
                            call(item, b, graph)
                            p.sync()
                            for i in range(n_unique):
                                ious.append(C.iou(p.to_host(None, i), single_masks[(ii, i)]))
                t_e = time.time()
                if rep < 0:
                    continue
                med = C.median(per_call)
                row = {**meta, "rep": rep, "call_ms": round(med, 3), "per_prompt_ms": round(med / b, 3),
                       "wall_s": round(t_e - t_s, 2), **tg.window_t(t_s, t_e)}
                if rep == 0 and ious:
                    row["miou_vs_b1"] = round(100 * float(np.mean(ious)), 3)
                    row["min_iou_vs_b1"] = round(100 * float(np.min(ious)), 3)
                C.write_result(row)
                rows.append(row)
            s = {**meta, "type": "summary", "status": "ok"}
            for k in ("call_ms", "per_prompt_ms", "gpu_util_pct", "power_in_w"):
                s[k] = round(C.median([r.get(k) for r in rows]), 3)
            s.update({k: v for k, v in rows[0].items() if k.startswith("miou") or k.startswith("min_iou")})
            s.update(tg.summary())
            s["max_rss_mb"] = C.max_rss_mb()
            C.write_result(s)
    tg.close()


if __name__ == "__main__":
    main()
