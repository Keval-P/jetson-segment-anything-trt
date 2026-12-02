"""Builds the same engines as build_engines.sh through the TensorRT Python API, for machines where the installed
trtexec does not match the Python TensorRT version (the x86 PC: system trtexec 11.0, pip TensorRT 10.16).

Same settings: FP16 (or FP32), 2 GB workspace, the decoder with the prompt-batch profile 1..16 (opt 1).
Appends the build time to $SAM_RESULTS/engine_builds.jsonl.
Usage: python tools/build_engines_pyapi.py --model efficientsam-ti [encoder_fp16 decoder_fp16 decoder_fp32]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import tensorrt as trt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common as C  # noqa: E402

LOG = trt.Logger(trt.Logger.WARNING)


def profile(fam):
    if fam == "sam2":
        mk = lambda b, n: {"point_coords": (b, n, 2), "point_labels": (b, n), "mask_input": (b, 1, 256, 256),
                           "has_mask": (b,), "single_mask": (b,)}
        return mk(1, 1), mk(1, 3), mk(16, 8)
    n = C.ESAM_MAX_POINTS
    mk = lambda b: {"point_coords": (b, n, 2), "point_labels": (b, n)}
    return mk(1), mk(1), mk(16)


def build(model, name):
    d = C.ENGINES / model
    out = d / f"{name}.engine"
    if out.exists():
        print("have", out)
        return
    part, prec = name.split("_")
    b = trt.Builder(LOG)
    net = b.create_network(0)
    parser = trt.OnnxParser(net, LOG)
    if not parser.parse_from_file(str(d / f"{part}.onnx")):
        raise RuntimeError([parser.get_error(i) for i in range(parser.num_errors)])
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    if prec == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    if part == "decoder":
        p = b.create_optimization_profile()
        mn, op, mx = profile(C.MODELS[model]["family"])
        for k in mn:
            p.set_shape(k, mn[k], op[k], mx[k])
        cfg.add_optimization_profile(p)
    t0 = time.time()
    blob = b.build_serialized_network(net, cfg)
    dt = time.time() - t0
    out.write_bytes(bytes(blob))
    rec = {"model": model, "engine": name, "build_s": round(dt, 1), "build_s_source": "TensorRT Python API",
           "mb": round(out.stat().st_size / 1e6, 1), "trt": trt.__version__}
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    with open(C.RESULTS / "engine_builds.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("engines", nargs="*", default=["encoder_fp16", "decoder_fp16", "decoder_fp32"])
    a = ap.parse_args()
    for e in a.engines:
        build(a.model, e)
