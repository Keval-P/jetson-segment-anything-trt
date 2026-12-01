"""Explicit INT8 encoder (Q/DQ nodes) with NVIDIA ModelOpt's PyTorch quantizer, then a TensorRT engine.

mtq.INT8_DEFAULT_CFG: INT8 inputs and per-channel INT8 weights for every nn.Linear and nn.Conv2d of the encoder
(attention projections, MLPs, patch embedding, necks); attention's own matrix products and the norms stay FP16.
Calibration (max) runs the fake-quantized PyTorch model on the GPU over the same 32 calibration images as
quantize_int8.py, then the model is exported to engines/<model>/encoder_int8qdq.onnx and built with
trtexec --fp16 --int8 into encoder_int8qdq.engine.

Why a second INT8 path: TensorRT's implicit calibration (quantize_int8.py) leaves the fused transformer blocks in
FP16, so that engine is no faster than FP16. Explicit Q/DQ tells TensorRT exactly which tensors are INT8.
Usage: flock ~/.gpu.lock python quantize_int8_qdq.py --model sam2.1-tiny
"""
import argparse
import json
import subprocess
import time

import torch

import common as C
import models
from quantize_int8 import calib_images


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    a = ap.parse_args()
    import modelopt.torch.quantization as mtq
    d = C.ENGINES / a.model
    onnx_path = d / "encoder_int8qdq.onnx"
    eng = d / "encoder_int8qdq.engine"
    if not onnx_path.exists():
        enc, _, fam = models.load(a.model)
        xs = [torch.from_numpy(x).cuda() for x in calib_images()]

        def loop(m):
            with torch.no_grad():
                for x in xs:
                    m(x)
        t = time.time()
        mtq.quantize(enc, mtq.INT8_DEFAULT_CFG, forward_loop=loop)
        n_q = sum(1 for n, m in enc.named_modules() if type(m).__name__ == "TensorQuantizer" and m.is_enabled)
        print(f"calibrated in {time.time() - t:.0f} s, {n_q} quantizers enabled", flush=True)
        with torch.no_grad():
            torch.onnx.export(enc, (xs[0],), str(onnx_path), input_names=["image"],
                              output_names=models.ENC_OUTPUTS[fam], opset_version=17, dynamo=False)
        del enc, xs
        torch.cuda.empty_cache()
    if eng.exists():
        print("have", eng)
        return
    t = time.time()
    log = C.ROOT / "logs" / f"build_{a.model}_encoder_int8qdq.log"
    with open(log, "w") as f:
        r = subprocess.run(["trtexec", f"--onnx={onnx_path}",
                            f"--saveEngine={eng}", "--skipInference", "--memPoolSize=workspace:2048", "--fp16",
                            "--int8"], stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        raise SystemExit(f"trtexec failed, see {log}")
    rec = {"model": a.model, "engine": "encoder_int8qdq", "build_s": round(time.time() - t),
           "mb": round(C.file_mb(eng)), "note": "ModelOpt INT8 Q/DQ (Linear + Conv), max calibration, 32 images"}
    with open(C.RESULTS / "engine_builds.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec)


if __name__ == "__main__":
    main()
