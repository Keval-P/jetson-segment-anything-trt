"""ctypes binding of the pure CUDA engine (libsamcuda.so, built from pure_cuda/src with CMake).

Only numpy and ctypes on the Python side: no PyTorch, TensorRT, ONNX Runtime or CuPy in the process.
The library is looked up in $SAM_CUDA_LIB, then pure_cuda/build/libsamcuda.so.
"""
import ctypes as ct
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
_P = ct.c_void_p
_F = ct.POINTER(ct.c_float)


def _lib(path=None):
    path = path or os.environ.get("SAM_CUDA_LIB") or str(HERE / "build" / "libsamcuda.so")
    lib = ct.CDLL(path)
    sig = {
        "sam_create": (_P, [ct.c_char_p, ct.c_int]),
        "sam_destroy": (None, [_P]),
        "sam_dim": (ct.c_int, [_P]),
        "sam_device_bytes": (ct.c_size_t, [_P]),
        "sam_set_graphs": (None, [_P, ct.c_int]),
        "sam_set_image": (ct.c_int, [_P, ct.c_void_p, ct.c_int, ct.c_int]),
        "sam_encode": (None, [_P]),
        "sam_encode_blocks": (None, [_P, ct.c_int]),
        "sam_set_prompt": (None, [_P, _F, _F, ct.c_int]),
        "sam_decode": (None, [_P]),
        "sam_post": (None, [_P]),
        "sam_sync": (None, [_P]),
        "sam_cc": (None, [_P]),
        "sam_cc_stats": (None, [_P, ct.c_void_p]),
        "sam_get_mask": (None, [_P, ct.c_void_p]),
        "sam_get_score": (ct.c_float, [_P]),
        "sam_get_tensor": (ct.c_long, [_P, ct.c_char_p, _F, ct.c_long]),
        "sam_set_tensor": (ct.c_long, [_P, ct.c_char_p, _F, ct.c_long]),
        "sam_selftest": (None, [_P, _F, _F]),
        "sam_profile": (None, [_P, ct.c_int, ct.c_char_p, ct.c_int]),
        "sam_bench_gemm": (ct.c_float, [_P, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_int]),
    }
    for name, (res, args) in sig.items():
        f = getattr(lib, name)
        f.restype, f.argtypes = res, args
    return lib


class SamCuda:
    def __init__(self, weights, cublas=False, graphs=True, lib=None):
        self.lib = _lib(lib)
        self.e = self.lib.sam_create(str(weights).encode(), int(cublas))
        self.lib.sam_set_graphs(self.e, int(graphs))
        self.h = self.w = 0

    def set_image(self, img):
        img = np.ascontiguousarray(img, np.uint8)
        self.h, self.w = img.shape[:2]
        if self.lib.sam_set_image(self.e, img.ctypes.data, self.h, self.w):
            raise ValueError(f"image {img.shape} too large")

    def encode(self):
        self.lib.sam_encode(self.e)

    def set_prompt(self, coords, labels):
        """coords [N,2] in the 1024 x 1024 frame, labels [N], N <= 6 (padding points are added)."""
        c = np.ascontiguousarray(coords, np.float32).reshape(-1)
        l = np.ascontiguousarray(labels, np.float32).reshape(-1)
        self.lib.sam_set_prompt(self.e, c.ctypes.data_as(_F), l.ctypes.data_as(_F), len(l))

    def decode(self):
        self.lib.sam_decode(self.e)

    def post(self):
        self.lib.sam_post(self.e)

    def cc(self):
        self.lib.sam_cc(self.e)

    def cc_stats(self):
        out = np.zeros(2, np.int32)
        self.lib.sam_cc_stats(self.e, out.ctypes.data)
        return int(out[0]), int(out[1])

    def sync(self):
        self.lib.sam_sync(self.e)

    def mask(self):
        out = np.empty((self.h, self.w), np.uint8)
        self.lib.sam_get_mask(self.e, out.ctypes.data)
        return out.astype(bool)

    def score(self):
        return float(self.lib.sam_get_score(self.e))

    def tensor(self, name):
        n = self.lib.sam_get_tensor(self.e, name.encode(), None, 0)
        if n < 0:
            raise KeyError(name)
        out = np.empty(n, np.float32)
        self.lib.sam_get_tensor(self.e, name.encode(), out.ctypes.data_as(_F), n)
        return out

    def put_tensor(self, name, a):
        a = np.ascontiguousarray(a, np.float32).reshape(-1)
        if self.lib.sam_set_tensor(self.e, name.encode(), a.ctypes.data_as(_F), a.size) < 0:
            raise KeyError(name)

    def encode_blocks(self, n):
        self.lib.sam_encode_blocks(self.e, n)

    def device_mb(self):
        return self.lib.sam_device_bytes(self.e) / 2**20

    def profile(self, part):
        """{op name: ms} of one eager encoder (part 0) or decoder (part 1) run."""
        buf = ct.create_string_buffer(8192)
        self.lib.sam_profile(self.e, part, buf, 8192)
        return {l.split()[0]: float(l.split()[1]) for l in buf.value.decode().splitlines()}

    def selftest(self):
        g, a = ct.c_float(), ct.c_float()
        self.lib.sam_selftest(self.e, ct.byref(g), ct.byref(a))
        return g.value, a.value

    def bench_gemm(self, m, n, k, cublas=False, iters=50):
        return self.lib.sam_bench_gemm(self.e, m, n, k, int(cublas), iters)
