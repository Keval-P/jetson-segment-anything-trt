"""Step 3: native TensorRT engines (built by build_engines.sh), with the PyTorch pre/post-processing of step 1 so
only the inference runtime changes. Encoder FP16 or INT8 (+FP16 fallback), decoder FP16 (or FP32).
Usage: python s3_trt.py --model sam2.1-tiny --enc fp16 --dec fp16
"""
import argparse

import tensorrt as trt
import torch

import bench
import common as C
import models
from trt_common import Engine


class TrtTorchRunner:
    def __init__(self, name, enc_prec, dec_prec):
        self.fam = C.MODELS[name]["family"]
        self.mode = C.MODELS[name]["upsample"]
        d = C.ENGINES / name
        self.enc_e = Engine(d / f"encoder_{enc_prec}.engine")
        self.dec_e = Engine(d / f"decoder_{dec_prec}.engine")
        self.stream = torch.cuda.Stream()
        self.feats = {n: torch.empty(self.enc_e.out_shape(n), device="cuda") for n in self.enc_e.outputs}
        for n, t in self.feats.items():
            self.enc_e.set_output(n, t.data_ptr())
        self._out = {}

    def sync(self):
        torch.cuda.synchronize()

    def pre(self, img):
        return bench.torch_pre(img).contiguous()

    def enc(self, x):
        self.enc_e.set_inputs({"image": (x.data_ptr(), x.shape)})
        torch.cuda.current_stream().synchronize()
        self.enc_e.run(self.stream.cuda_stream)
        self.stream.synchronize()
        return [self.feats[n] for n in models.ENC_OUTPUTS[self.fam]]

    def dec(self, feats, coords, labels, single):
        args = [t.contiguous() for t in models.decoder_inputs(self.fam, feats, coords, labels, single_mask=single)]
        self.dec_e.set_inputs({n: (t.data_ptr(), t.shape) for n, t in zip(models.DEC_INPUTS[self.fam], args)})
        for n in self.dec_e.outputs:
            shape = self.dec_e.out_shape(n)
            if n not in self._out or tuple(self._out[n].shape) != shape:
                self._out[n] = torch.empty(shape, device="cuda")
            self.dec_e.set_output(n, self._out[n].data_ptr())
        torch.cuda.current_stream().synchronize()
        self.dec_e.run(self.stream.cuda_stream)
        self.stream.synchronize()
        return self._out["mask"]

    def post(self, logits, h, w):
        return bench.torch_post(logits, h, w, self.mode)

    def to_host(self, m):
        return m[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--enc", default="fp16")
    ap.add_argument("--dec", default="fp16")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    r = TrtTorchRunner(a.model, a.enc, a.dec)
    meta = {"step": "3_trt", "runtime": f"TensorRT {trt.__version__}", "model": a.model,
            "prec": f"enc {a.enc} / dec {a.dec}", "variant": "torch pre/post"}
    rows = bench.run(r, meta, data, tegra=tg)
    d = C.ENGINES / a.model
    bench.summary(rows, meta, tg, {"enc_engine_mb": round(C.file_mb(d / f"encoder_{a.enc}.engine"), 1),
                                   "dec_engine_mb": round(C.file_mb(d / f"decoder_{a.dec}.engine"), 1),
                                   "enc_act_mb": round(r.enc_e.device_mb, 1), "dec_act_mb": round(r.dec_e.device_mb, 1)})
    tg.close()


if __name__ == "__main__":
    main()
