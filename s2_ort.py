"""Step 2: ONNX Runtime with the CUDA execution provider (FP32) and the TensorRT execution provider (FP16).

Same ONNX files as step 3, same PyTorch pre/post-processing as step 1. Inputs and outputs stay in torch CUDA
tensors through I/O binding, so no host copies are added.
--ln-fp32 sets the TensorRT EP option trt_layer_norm_fp32_fallback (layer norms in FP32, the rest FP16).
Usage: python s2_ort.py --model sam2.1-tiny --ep cuda|trt [--ln-fp32]
"""
import argparse

import numpy as np
import onnxruntime as ort
import torch

import bench
import common as C
import models

MAX_B, MAX_N = 16, 8


def profile_shapes(fam):
    if fam == "sam2":
        f = "image_embed:1x256x64x64,feat_s0:1x32x256x256,feat_s1:1x64x128x128,"
        mk = lambda b, n: (f + f"point_coords:{b}x{n}x2,point_labels:{b}x{n},mask_input:{b}x1x256x256,"
                           f"has_mask:{b},single_mask:{b}")
        return mk(1, 1), mk(1, 3), mk(MAX_B, MAX_N)
    n = C.ESAM_MAX_POINTS
    mk = lambda b: f"image_embed:1x256x64x64,point_coords:{b}x{n}x2,point_labels:{b}x{n}"
    return mk(1), mk(1), mk(MAX_B)


class OrtRunner:
    def __init__(self, name, ep, ln_fp32=False):
        self.fam = C.MODELS[name]["family"]
        self.mode = C.MODELS[name]["upsample"]
        d = C.ENGINES / name
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        cuda = ("CUDAExecutionProvider", {"device_id": 0, "cudnn_conv_algo_search": "EXHAUSTIVE"})
        sess = {}
        for part in ("encoder", "decoder"):
            if ep == "trt":
                o = {"trt_fp16_enable": True, "trt_engine_cache_enable": True,
                     "trt_engine_cache_path": str(d / ("ort_trt_cache_lnfp32" if ln_fp32 else "ort_trt_cache")),
                     "trt_timing_cache_enable": True, "trt_max_workspace_size": 2 << 30,
                     "trt_layer_norm_fp32_fallback": ln_fp32}
                if part == "decoder":
                    mn, op, mx = profile_shapes(self.fam)
                    o.update(trt_profile_min_shapes=mn, trt_profile_opt_shapes=op, trt_profile_max_shapes=mx)
                prov = [("TensorrtExecutionProvider", o), cuda]
            else:
                prov = [cuda]
            sess[part] = ort.InferenceSession(str(d / f"{part}.onnx"), so, providers=prov)
        self.enc_s, self.dec_s = sess["encoder"], sess["decoder"]
        self.providers = self.enc_s.get_providers()
        self.enc_out = [o.name for o in self.enc_s.get_outputs()]
        shapes = {"image_embed": (1, 256, 64, 64), "feat_s0": (1, 32, 256, 256), "feat_s1": (1, 64, 128, 128)}
        self.feats = [torch.empty(shapes[n], device="cuda") for n in self.enc_out]
        self.dec_in = [i.name for i in self.dec_s.get_inputs()]

    def sync(self):
        torch.cuda.synchronize()

    @staticmethod
    def _bind(io, name, t, inp=True):
        (io.bind_input if inp else io.bind_output)(name, "cuda", 0, np.float32, tuple(t.shape), t.data_ptr())

    def pre(self, img):
        return bench.torch_pre(img).contiguous()

    def enc(self, x):
        io = self.enc_s.io_binding()
        self._bind(io, "image", x)
        for n, t in zip(self.enc_out, self.feats):
            self._bind(io, n, t, False)
        io.synchronize_inputs()
        self.enc_s.run_with_iobinding(io)
        io.synchronize_outputs()
        return self.feats

    def dec(self, feats, coords, labels, single):
        args = [t.contiguous() for t in models.decoder_inputs(self.fam, feats, coords, labels, single_mask=single)]
        b = args[-1].shape[0] if self.fam == "sam2" else args[1].shape[0]
        mask = torch.empty(b, 1, 256, 256, device="cuda")
        score = torch.empty(b, 1, device="cuda")
        io = self.dec_s.io_binding()
        for n, t in zip(models.DEC_INPUTS[self.fam], args):
            self._bind(io, n, t)
        self._bind(io, "mask", mask, False)
        self._bind(io, "score", score, False)
        io.synchronize_inputs()
        self.dec_s.run_with_iobinding(io)
        io.synchronize_outputs()
        return mask

    def post(self, logits, h, w):
        return bench.torch_post(logits, h, w, self.mode)

    def to_host(self, m):
        return m[0].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    ap.add_argument("--ep", default="cuda", choices=["cuda", "trt"])
    ap.add_argument("--ln-fp32", action="store_true", help="TensorRT EP: keep layer norms in FP32")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    data = C.load_images(limit=a.limit)
    tg = C.Tegra()
    r = OrtRunner(a.model, a.ep, a.ln_fp32)
    meta = {"step": "2_ort", "runtime": f"ONNX Runtime {ort.__version__}", "model": a.model,
            "prec": "fp16" if a.ep == "trt" else "fp32", "variant": f"{a.ep}_ep" + ("_lnfp32" if a.ln_fp32 else "")}
    print("providers:", r.providers, flush=True)
    rows = bench.run(r, meta, data, tegra=tg)
    bench.summary(rows, meta, tg, {"providers": r.providers})
    tg.close()


if __name__ == "__main__":
    main()
