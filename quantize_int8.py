"""INT8 encoder engine: TensorRT post-training calibration (IInt8EntropyCalibrator2, INT8 + FP16 kernels) on 32
COCO val2017 images that are not in the evaluation set (data/subset.json "calib"), pre-processed exactly like the
pipeline. Writes engines/<model>/encoder_int8.engine and the calibration cache next to it.

ModelOpt ONNX quantization (explicit Q/DQ) was tried first and stopped: its ONNX Runtime calibrator keeps every
activation of the 1024 x 1024 encoder in host memory (6.6 GB resident for SAM 2.1 tiny after a few images, more
than the board can spare). TensorRT's calibrator builds histograms on the GPU instead.
FP8 is not an option: Orin (sm_87) has no FP8 tensor cores.
Usage: python quantize_int8.py --model sam2.1-tiny
"""
import argparse
import json
import time

import cupy as cp
import cv2
import numpy as np
import tensorrt as trt

import common as C

N_CALIB = 32
LOG = trt.Logger(trt.Logger.WARNING)


def calib_images():
    sub = C.load_subset()
    mean = np.array(C.MEAN, np.float32)
    std = np.array(C.STD, np.float32)
    for im in sub["calib"][:N_CALIB]:
        rgb = cv2.imread(str(C.COCO / "val2017" / im["file"]))[:, :, ::-1].astype(np.float32) / 255.0
        # COCO images are <= 640 px, so this is an upscale; INTER_LINEAR = half-pixel bilinear like the pipeline
        x = cv2.resize(rgb, (C.IMG_SIZE, C.IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        yield np.ascontiguousarray(((x - mean) / std).transpose(2, 0, 1)[None])


class Calibrator(trt.IInt8EntropyCalibrator2):
    def __init__(self, cache):
        super().__init__()
        self.it = calib_images()
        self.buf = cp.empty((1, 3, C.IMG_SIZE, C.IMG_SIZE), cp.float32)
        self.cache = cache
        self.n = 0

    def get_batch_size(self):
        return 1

    def get_batch(self, names):
        try:
            x = next(self.it)
        except StopIteration:
            return None
        self.buf.set(x)
        cp.cuda.Device().synchronize()
        self.n += 1
        return [int(self.buf.data.ptr)]

    def read_calibration_cache(self):
        return self.cache.read_bytes() if self.cache.exists() else None

    def write_calibration_cache(self, cache):
        self.cache.write_bytes(bytes(cache))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(C.MODELS))
    a = ap.parse_args()
    d = C.ENGINES / a.model
    out = d / "encoder_int8.engine"
    if out.exists():
        print("have", out)
        return
    builder = trt.Builder(LOG)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, LOG)
    if not parser.parse_from_file(str(d / "encoder.onnx")):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 << 30)
    cfg.set_flag(trt.BuilderFlag.FP16)
    cfg.set_flag(trt.BuilderFlag.INT8)
    calib = Calibrator(d / "encoder_int8.calib")
    cfg.int8_calibrator = calib
    t = time.time()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("INT8 build failed")
    out.write_bytes(bytes(blob))
    dt = round(time.time() - t)
    rec = {"model": a.model, "engine": "encoder_int8", "build_s": dt, "mb": round(C.file_mb(out)),
           "note": f"TensorRT entropy calibration, {calib.n} images, build includes calibration"}
    with open(C.RESULTS / "engine_builds.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(rec)


if __name__ == "__main__":
    main()
