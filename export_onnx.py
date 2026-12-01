"""Exports the encoder and decoder modules of models.py to ONNX (FP32, opset 17) and checks them against PyTorch
with ONNX Runtime on the CPU.

engines/<model>/encoder.onnx   image [1,3,1024,1024] -> encoder features
engines/<model>/decoder.onnx   dynamic prompt batch B (and dynamic point count N for SAM 2)
Usage: python export_onnx.py --model sam2.1-tiny
"""
import argparse
import json

import numpy as np
import torch

import common as C
import models


def export(name):
    enc, dec, fam = models.load(name, device="cpu")
    out = C.ENGINES / name
    out.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, 1024, 1024)
    with torch.inference_mode():
        feats = enc(x)
    torch.onnx.export(enc, (x,), str(out / "encoder.onnx"), input_names=["image"],
                      output_names=models.ENC_OUTPUTS[fam], opset_version=17, dynamo=False)
    b, n = 2, 3 if fam == "sam2" else C.ESAM_MAX_POINTS
    coords = torch.rand(b, n, 2) * 1024
    labels = torch.tensor([[2.0, 3.0, -1.0]] * b) if fam == "sam2" else torch.tensor([[2.0, 3.0] + [-1.0] * 4] * b)
    if fam == "sam2":
        args = (*feats, coords, labels, torch.randn(b, 1, 256, 256), torch.zeros(b), torch.ones(b))
        dyn = {"point_coords": {0: "B", 1: "N"}, "point_labels": {0: "B", 1: "N"}, "mask_input": {0: "B"},
               "has_mask": {0: "B"}, "single_mask": {0: "B"}, "mask": {0: "B"}, "score": {0: "B"}}
    else:
        args = (feats, coords, labels)
        dyn = {"point_coords": {0: "B"}, "point_labels": {0: "B"}, "mask": {0: "B"}, "score": {0: "B"}}
    torch.onnx.export(dec, args, str(out / "decoder.onnx"), input_names=models.DEC_INPUTS[fam],
                      output_names=["mask", "score"], dynamic_axes=dyn, opset_version=17, dynamo=False)
    for f in ("encoder", "decoder"):
        import onnxslim
        onnxslim.slim(str(out / f"{f}.onnx"), str(out / f"{f}.onnx"))
    # check with ONNX Runtime (CPU, FP32)
    import onnxruntime as ort
    rep = {}
    s = ort.InferenceSession(str(out / "encoder.onnx"), providers=["CPUExecutionProvider"])
    o = s.run(None, {"image": x.numpy()})
    feats_t = feats if isinstance(feats, tuple) else (feats,)
    rep["encoder_max_abs_diff"] = [float(np.abs(a - t.numpy()).max()) for a, t in zip(o, feats_t)]
    s = ort.InferenceSession(str(out / "decoder.onnx"), providers=["CPUExecutionProvider"])
    dargs = args if fam == "sam2" else (feats, coords, labels)
    o = s.run(None, {k: v.numpy() for k, v in zip(models.DEC_INPUTS[fam], dargs)})
    with torch.inference_mode():
        ref = dec(*dargs)
    rep["decoder_mask_max_abs_diff"] = float(np.abs(o[0] - ref[0].numpy()).max())
    rep["decoder_mask_sign_agree_pct"] = float(100 * ((o[0] > 0) == (ref[0].numpy() > 0)).mean())
    rep["encoder_onnx_mb"] = round(C.file_mb(out / "encoder.onnx"), 1)
    rep["decoder_onnx_mb"] = round(C.file_mb(out / "decoder.onnx"), 1)
    (out / "export_check.json").write_text(json.dumps(rep, indent=1))
    print(name, rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    export(ap.parse_args().model)
