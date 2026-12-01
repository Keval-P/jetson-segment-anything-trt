"""The GPU-only pipeline of steps 4-6: TensorRT engines plus the custom kernels in cuda/kernels.cu, on CuPy device
buffers and one CUDA stream. No PyTorch is imported.

Data path for one image and one prompt:
  decoded uint8 image (host, copied once into pinned memory that the GPU reads directly, no cudaMemcpy)
  -> preprocess kernel -> encoder engine -> features (stay on the GPU, cached per image)
  -> prompt (a few floats, pinned host -> device) -> decoder engine -> 256x256 logits
  -> upsample_mask kernel -> uint8 mask at the image size + area / bbox -> connected-component kernels
Nothing goes back to the host until the caller asks for a mask or the stats.
"""
from pathlib import Path

import cupy as cp
import numpy as np

import common as C
from trt_common import Engine

SRC = (Path(__file__).resolve().parent / "cuda" / "kernels.cu").read_text()
MAX_B, MAX_N, MAX_HW = 16, 8, 640 * 640
BIG = 0x7FFFFFFF


def pinned(shape, dtype):
    mem = cp.cuda.alloc_pinned_memory(int(np.prod(shape)) * np.dtype(dtype).itemsize)
    return np.frombuffer(mem, dtype, int(np.prod(shape))).reshape(shape), mem


def device_view(mem, shape, dtype):
    """A CuPy array over pinned host memory (unified addressing: the GPU reads it in place)."""
    um = cp.cuda.UnownedMemory(mem.ptr, mem.size(), mem)
    return cp.ndarray(shape, dtype, cp.cuda.MemoryPointer(um, 0))


class GpuPipeline:
    def __init__(self, name, enc_prec="fp16", dec_prec="fp16"):
        self.name = name
        self.fam = C.MODELS[name]["family"]
        self.bicubic = int(C.MODELS[name]["upsample"] == "bicubic")
        self.stream = cp.cuda.Stream(non_blocking=True)
        mod = cp.RawModule(code=SRC, options=("-std=c++17",))
        self.k = {n: mod.get_function(n) for n in ("preprocess", "upsample_mask", "cc_init", "cc_merge",
                                                    "cc_compress", "cc_largest", "reset_stats")}
        d = C.ENGINES / name
        self.enc_e = Engine(d / f"encoder_{enc_prec}.engine")
        self.dec_e = Engine(d / f"decoder_{dec_prec}.engine")
        # buffers
        self.img_host, self._img_mem = pinned((MAX_HW * 3,), np.uint8)
        self.img_dev = device_view(self._img_mem, (MAX_HW * 3,), np.uint8)
        self.x = cp.empty((1, 3, C.IMG_SIZE, C.IMG_SIZE), cp.float32)
        self.feats = {n: cp.empty(self.enc_e.out_shape(n), cp.float32) for n in self.enc_e.outputs}
        self.enc_e.set_inputs({"image": (self.x.data.ptr, self.x.shape)})
        for n, a in self.feats.items():
            self.enc_e.set_output(n, a.data.ptr)
        self.p_host = {}
        self.p_dev = {}
        for n, shape in (("point_coords", (MAX_B, MAX_N, 2)), ("point_labels", (MAX_B, MAX_N)),
                         ("has_mask", (MAX_B,)), ("single_mask", (MAX_B,))):
            self.p_host[n] = pinned(shape, np.float32)
            self.p_dev[n] = cp.zeros(shape, cp.float32)
        self.mask_input = cp.zeros((MAX_B, 1, 256, 256), cp.float32)
        self.logits = cp.empty((MAX_B, 1, 256, 256), cp.float32)
        self.score = cp.empty((MAX_B, 1), cp.float32)
        self.mask = cp.empty((MAX_B, MAX_HW), cp.uint8)
        self.stats = cp.zeros((MAX_B, 8), cp.int32)
        self.cc_labels = cp.empty((MAX_HW,), cp.int32)
        self.cc_area = cp.zeros((MAX_HW,), cp.int32)
        self.cc_out = self.stats[0, 5:7]     # [n_components, largest area] of prompt 0
        self._dec_shape = None
        self.h = self.w = 0

    # ------------------------------------------------------------------ stages
    def sync(self):
        self.stream.synchronize()

    def pre(self, img):
        h, w = img.shape[:2]
        self.h, self.w = h, w
        np.copyto(self.img_host[: h * w * 3], img.reshape(-1))
        S = C.IMG_SIZE
        with self.stream:
            self.k["preprocess"]((S // 16, S // 16), (16, 16),
                                 (self.img_dev, np.int32(h), np.int32(w), np.int32(w * 3), self.x, np.int32(S),
                                  np.int32(S), np.int32(S), *[np.float32(m) for m in C.MEAN],
                                  *[np.float32(1.0 / s) for s in C.STD]))
        return self.x

    def enc(self, x=None):
        self.enc_e.run(self.stream.ptr)
        return self.feats

    def set_prompts(self, coords, labels, single, has_mask=None):
        """coords [B,N,2], labels [B,N] float32 (packed), single [B]. Copies a few bytes to the GPU."""
        b, n = labels.shape
        hc, hl = self.p_host["point_coords"][0], self.p_host["point_labels"][0]
        hc.reshape(-1)[: b * n * 2] = coords.reshape(-1)
        hl.reshape(-1)[: b * n] = labels.reshape(-1)
        self.p_host["single_mask"][0][:b] = single
        self.p_host["has_mask"][0][:b] = 0 if has_mask is None else has_mask
        with self.stream:
            for k, cnt in (("point_coords", b * n * 2), ("point_labels", b * n), ("single_mask", b),
                           ("has_mask", b)):
                src = self.p_host[k][0].reshape(-1)[:cnt]
                dst = self.p_dev[k].reshape(-1)[:cnt]
                cp.cuda.runtime.memcpyAsync(dst.data.ptr, src.ctypes.data, cnt * 4,
                                            cp.cuda.runtime.memcpyHostToDevice, self.stream.ptr)
        self._bind_dec(b, n)

    def _bind_dec(self, b, n):
        if self._dec_shape == (b, n):
            return
        f = self.feats
        if self.fam == "sam2":
            ins = {"image_embed": f["image_embed"], "feat_s0": f["feat_s0"], "feat_s1": f["feat_s1"]}
            shapes = {"point_coords": (b, n, 2), "point_labels": (b, n), "mask_input": (b, 1, 256, 256),
                      "has_mask": (b,), "single_mask": (b,)}
            bufs = {"point_coords": self.p_dev["point_coords"], "point_labels": self.p_dev["point_labels"],
                    "mask_input": self.mask_input, "has_mask": self.p_dev["has_mask"],
                    "single_mask": self.p_dev["single_mask"]}
        else:
            ins = {"image_embed": f["image_embed"]}
            shapes = {"point_coords": (b, n, 2), "point_labels": (b, n)}
            bufs = {"point_coords": self.p_dev["point_coords"], "point_labels": self.p_dev["point_labels"]}
        spec = {k: (v.data.ptr, v.shape) for k, v in ins.items()}
        spec.update({k: (bufs[k].data.ptr, shapes[k]) for k in shapes})
        self.dec_e.set_inputs(spec)
        self.dec_e.set_output("mask", self.logits.data.ptr)
        self.dec_e.set_output("score", self.score.data.ptr)
        self._dec_shape = (b, n)

    def dec_run(self):
        self.dec_e.run(self.stream.ptr)

    def dec(self, feats, coords, labels, single):
        self.set_prompts(coords, labels, single)
        self.dec_run()
        return self.logits

    def post_run(self, b=1):
        h, w = self.h, self.w
        with self.stream:
            n = max(b * 8, 1)
            self.k["reset_stats"](((n + 255) // 256,), (256,), (self.stats, np.int32(b), self.cc_area, np.int32(0)))
            self.k["upsample_mask"](((w + 31) // 32, (h + 7) // 8, b), (32, 8),
                                    (self.logits, np.int32(256), np.int32(256), self.mask, np.int32(h), np.int32(w),
                                     np.int32(self.bicubic), self.stats))

    def post(self, logits, h, w):
        self.post_run(self._dec_shape[0])
        return self.mask

    def cc(self, h=None, w=None):
        """Connected components of the mask of prompt 0 (8-connected): count and largest area into stats[0,5:7]."""
        h, w = self.h, self.w
        n = h * w
        g = ((n + 255) // 256,)
        with self.stream:
            self.k["reset_stats"](g, (256,), (self.cc_area, np.int32(0), self.cc_area, np.int32(n)))
            self.cc_out.fill(0)
            m = self.mask[0]
            self.k["cc_init"](g, (256,), (m, self.cc_labels, np.int32(n)))
            self.k["cc_merge"](((w + 31) // 32, (h + 7) // 8), (32, 8), (m, self.cc_labels, np.int32(h), np.int32(w)))
            self.k["cc_compress"](g, (256,), (self.cc_labels, self.cc_area, self.stats[0, 5:], np.int32(n)))
            self.k["cc_largest"](g, (256,), (self.cc_labels, self.cc_area, self.stats[0, 5:], np.int32(n)))

    # ------------------------------------------------------------------ host side helpers (not timed)
    def to_host(self, m, i=0):
        self.sync()
        n = self.h * self.w
        return cp.asnumpy(self.mask.reshape(-1)[i * n:(i + 1) * n]).reshape(self.h, self.w).astype(bool)

    def stats_host(self, b=1):
        self.sync()
        return cp.asnumpy(self.stats[:b])

    def logits_host(self, b=1):
        self.sync()
        return cp.asnumpy(self.logits[:b])
