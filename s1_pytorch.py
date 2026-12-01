"""Step 1: PyTorch baseline, FP32 and FP16 (autocast).

FP32 is the reference: its masks are saved to refs/<model>.npz and every later step reports IoU against them.
Usage: python s1_pytorch.py --model sam2.1-tiny --prec fp32
"""
import argparse

import torch

import bench
import common as C
import models


class TorchRunner:
    def __init__(self, name, prec):
        self.enc_m, self.dec_m, self.fam = models.load(name)
        self.mode = C.MODELS[name]["upsample"]
        self.ac = dict(device_type="cuda", dtype=torch.float16, enabled=(prec == "fp16"))

    def sync(self):
        torch.cuda.synchronize()

    def pre(self, img):
        return bench.torch_pre(img)

    @torch.inference_mode()
    def enc(self, x):
        with torch.autocast(**self.ac):
            return self.enc_m(x)

    @torch.inference_mode()
    def dec(self, feats, coords, labels, single):
        with torch.autocast(**self.ac):
            return self.dec_m(*models.decoder_inputs(self.fam, feats, coords, labels, single_mask=single))[0]

    @torch.inference_mode()
    def post(self, logits, h, w):
        return bench.torch_post(logits, h, w, self.mode)

    def to_host(self, m):
        return m[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--prec", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    meta = {"step": "1_pytorch", "runtime": f"PyTorch {torch.__version__.split('+')[0]}", "model": a.model,
            "prec": a.prec, "variant": "eager"}
    r = TorchRunner(a.model, a.prec)
    rows = bench.run(r, meta, data, tegra=tg, save_ref=(a.prec == "fp32" and a.limit is None))
    enc = r.enc_m.m.image_encoder if r.fam == "sam2" else r.enc_m
    params = sum(p.numel() for p in enc.parameters()) / 1e6
    dparams = sum(p.numel() for p in r.dec_m.parameters()) / 1e6
    bench.summary(rows, meta, tg, {"enc_params_m": round(params, 2), "dec_params_m": round(dparams, 2),
                                   "torch_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20)})
    tg.close()


if __name__ == "__main__":
    main()
