"""Step 7: the pure CUDA engine (pure_cuda/), EfficientSAM only. Hand-written kernels for the whole network, no
TensorRT, no PyTorch and no ONNX Runtime in the process (numpy + ctypes on the Python side).

Same measurement loop as steps 1-4 (bench.run): pre = image copy + pre-processing kernel, enc = encoder graph,
dec = prompt + decoder graph, post = upscale + threshold kernel, each followed by a sync.
--interactive: the click protocol of steps 5/6 (3 clicks per object on the cached embedding); a click = prompt
upload + decoder graph + mask upscale + connected components, as in s5_interactive.py --graph.
Variants: --no-graphs (every kernel launched from the host), --cublas (the cuBLAS GEMM ablation; needs the
library built with -DSAM_CUBLAS_ABLATION=ON, passed with --lib), --fa-f16acc (FP16 accumulation inside the
encoder's flash attention; everything else unchanged).
Usage: python s7_pure_cuda.py --model efficientsam-ti --weights esam_ti.bin [--no-graphs] [--cublas --lib ...] [--fa-f16acc]
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

import bench
import common as C

sys.path.insert(0, str(Path(__file__).resolve().parent / "pure_cuda"))
from sam_cuda import SamCuda  # noqa: E402


class PureCudaRunner:
    def __init__(self, weights, graphs=True, cublas=False, lib=None):
        self.eng = SamCuda(weights, cublas=cublas, graphs=graphs, lib=lib)

    def sync(self):
        self.eng.sync()

    def pre(self, img):
        self.eng.set_image(img)

    def enc(self, x):
        self.eng.encode()

    def dec(self, feats, coords, labels, single):
        c, l = coords[0], labels[0]
        n = int((l != -1).sum())          # the engine pads to 6 points itself
        self.eng.set_prompt(c[:n], l[:n])
        self.eng.decode()

    def post(self, logits, h, w):
        self.eng.post()

    def to_host(self, m):
        return self.eng.mask()


def interactive(r, meta, data, tg, clicks_per_object=3):
    """Same protocol and result fields as s5_interactive.py."""
    eng = r.eng

    def one_pass(items, record):
        lat, lat1, lat2, enc_ms = [], [], [], []
        ious = [[] for _ in range(clicks_per_object)]
        for item in items:
            h, w = item["h"], item["w"]
            t0 = time.perf_counter()
            eng.set_image(item["img"])
            eng.encode()
            eng.sync()
            enc_ms.append((time.perf_counter() - t0) * 1e3)
            for inst in item["instances"]:
                clicks = [(inst["point"][0], inst["point"][1], 1)]
                for c in range(clicks_per_object):
                    coords, labels = C.pack_prompt("esam", {"box": None, "points": clicks}, h, w)
                    n = int((labels != -1).sum())
                    ta = time.perf_counter()
                    eng.set_prompt(coords[:n], labels[:n])
                    eng.decode()
                    eng.post()
                    eng.cc()
                    eng.sync()
                    dt = (time.perf_counter() - ta) * 1e3
                    lat.append(dt)
                    (lat1 if c == 0 else lat2).append(dt)
                    pred = eng.mask()
                    if record:
                        ious[c].append(C.iou(pred, inst["gt"]))
                    nxt = C.next_click(pred, inst["gt"])
                    clicks = clicks + [nxt if nxt is not None else clicks[-1]]
        return lat, lat1, lat2, enc_ms, ious

    one_pass(data[: C.WARMUP_IMAGES], False)
    rows = []
    for rep in range(C.REPEATS):
        t_s = time.time()
        lat, lat1, lat2, enc_ms, ious = one_pass(data, rep == 0)
        t_e = time.time()
        row = {**meta, "rep": rep, "clicks": len(lat), "click_ms": round(C.median(lat), 3),
               "click1_ms": round(C.median(lat1), 3), "click2plus_ms": round(C.median(lat2), 3),
               "click_p90_ms": round(float(np.percentile(lat, 90)), 3), "enc_ms": round(C.median(enc_ms), 3),
               "wall_s": round(t_e - t_s, 2), **tg.window_t(t_s, t_e)}
        if rep == 0:
            for c in range(clicks_per_object):
                row[f"miou_click{c + 1}"] = round(100 * float(np.mean(ious[c])), 2)
        C.write_result(row)
        rows.append(row)
    s = {**meta, "type": "summary", "status": "ok"}
    for k in ("click_ms", "click1_ms", "click2plus_ms", "click_p90_ms", "enc_ms", "gpu_util_pct", "power_in_w"):
        s[k] = round(C.median([x.get(k) for x in rows]), 3)
    s.update({k: v for k, v in rows[0].items() if k.startswith("miou")})
    s.update(tg.summary())
    s["max_rss_mb"] = C.max_rss_mb()
    C.write_result(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["efficientsam-ti", "efficientsam-s"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--no-graphs", action="store_true")
    ap.add_argument("--cublas", action="store_true")
    ap.add_argument("--fa-f16acc", action="store_true", help="FP16 accumulation inside the encoder's flash attention")
    ap.add_argument("--lib", default=None)
    ap.add_argument("--interactive", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    if a.fa_f16acc:
        os.environ["SAM_FA_F16ACC"] = "1"   # read by the library when the engine is created
    r = PureCudaRunner(a.weights, graphs=not a.no_graphs, cublas=a.cublas, lib=a.lib)
    variant = (("cuBLAS GEMM" if a.cublas else "own GEMM") + (", no graphs" if a.no_graphs else ", CUDA graphs")
               + (", FP16-acc attention" if a.fa_f16acc else ""))
    meta = {"step": "7_pure_cuda", "runtime": "pure CUDA (pure_cuda/)", "model": a.model, "prec": "fp16 / fp32 acc",
            "variant": variant}
    if a.interactive:
        meta.update(step="7_pure_cuda_interactive", variant="cached" + (" + CUDA graph" if not a.no_graphs else "")
                    + (", FP16-acc attention" if a.fa_f16acc else ""))
        interactive(r, meta, data, tg)
        tg.close()
        return
    rows = bench.run(r, meta, data, tegra=tg)
    bench.summary(rows, meta, tg, {"engine_device_mb": round(r.eng.device_mb(), 1)})
    tg.close()


if __name__ == "__main__":
    main()
