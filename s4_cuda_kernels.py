"""Step 4: TensorRT engines + custom CUDA pre/post-processing (cuda/kernels.cu), everything on the GPU, no PyTorch.

Adds a connected-component pass on every mask (count, largest component), timed separately as cc_ms and checked
against OpenCV in repetition 0 (cc_stats_match_pct).
Usage: python s4_cuda_kernels.py --model sam2.1-tiny --enc fp16 --dec fp16
"""
import argparse

import cupy as cp
import tensorrt as trt

import bench
import common as C
from gpu_pipeline import GpuPipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--enc", default="fp16")
    ap.add_argument("--dec", default="fp16")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    r = GpuPipeline(a.model, a.enc, a.dec)
    meta = {"step": "4_kernels", "runtime": f"TensorRT {trt.__version__} + CUDA kernels (CuPy {cp.__version__})",
            "model": a.model, "prec": f"enc {a.enc} / dec {a.dec}", "variant": "gpu pre/post"}
    rows = bench.run(r, meta, data, tegra=tg)
    bench.summary(rows, meta, tg)
    tg.close()


if __name__ == "__main__":
    main()
