"""Shared pieces for every step: model list, the evaluation set and its prompts, IoU, a tegrastats monitor and
result output.

Every step script writes one JSON line per measured repetition to results/results.jsonl with the fields
step, runtime, model, prec, variant, rep and the metrics, plus one "summary" line per configuration.
"""
import json
import os
import re
import resource
import statistics
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS_DIR = Path(os.environ.get("SAM_MODELS", ROOT / "models"))
ENGINES = Path(os.environ.get("SAM_ENGINES", ROOT / "engines"))
THIRD = Path(os.environ.get("SAM_THIRD", ROOT / "third_party"))
RESULTS = Path(os.environ.get("SAM_RESULTS", ROOT / "results"))
DATA = ROOT / "data"
COCO = Path(os.environ.get("SAM_COCO", DATA / "coco"))
REFS = Path(os.environ.get("SAM_REFS", ROOT / "refs"))         # FP32 PyTorch masks of step 1, the reference for "IoU vs FP32"

REPEATS = int(os.environ.get("REPEATS", 3))
WARMUP_IMAGES = 3
IMG_SIZE = 1024               # every model here takes a 1024 x 1024 input
LOWRES = 256                  # and returns 256 x 256 mask logits
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

MODELS = {
    # SAM 2.1 (Meta, Apache-2.0): Hiera image encoder, multi-scale features, two-way transformer decoder
    "sam2.1-tiny": {"family": "sam2", "cfg": "configs/sam2.1/sam2.1_hiera_t.yaml", "ckpt": "sam2.1_hiera_tiny.pt",
                    "upsample": "bilinear"},
    "sam2.1-small": {"family": "sam2", "cfg": "configs/sam2.1/sam2.1_hiera_s.yaml", "ckpt": "sam2.1_hiera_small.pt",
                     "upsample": "bilinear"},
    # EfficientSAM (Meta, Apache-2.0): plain ViT-Tiny / ViT-Small encoder (SAMI-pretrained), SAM-style decoder
    "efficientsam-ti": {"family": "esam", "dim": 192, "heads": 3, "ckpt": "efficient_sam_vitt.pt",
                        "upsample": "bicubic"},
    "efficientsam-s": {"family": "esam", "dim": 384, "heads": 6, "ckpt": "efficient_sam_vits.pt",
                       "upsample": "bicubic"},
}
MODEL_ORDER = list(MODELS)
ESAM_MAX_POINTS = 6           # the EfficientSAM decoder always sees 6 points, padded with label -1


# ---------------------------------------------------------------- evaluation set

def load_subset():
    return json.loads((DATA / "subset.json").read_text())


def load_images(subset=None, limit=None):
    """Decoded RGB uint8 images and boolean GT masks, all in host memory before any timing starts."""
    import cv2
    from pycocotools import mask as mu
    subset = subset or load_subset()
    out = []
    for im in subset["images"][:limit]:
        bgr = cv2.imread(str(COCO / "val2017" / im["file"]), cv2.IMREAD_COLOR)
        img = np.ascontiguousarray(bgr[:, :, ::-1])
        h, w = img.shape[:2]
        assert (h, w) == (im["h"], im["w"]), im["file"]
        insts = []
        for a in im["instances"]:
            seg = a["segmentation"]
            if isinstance(seg, list):
                rle = mu.merge(mu.frPyObjects(seg, h, w))
            elif isinstance(seg["counts"], list):
                rle = mu.frPyObjects(seg, h, w)
            else:
                rle = seg
            insts.append({**a, "gt": mu.decode(rle).astype(bool)})
        out.append({"id": im["id"], "file": im["file"], "img": img, "h": h, "w": w, "instances": insts})
    return out


def prompts_for(inst):
    """The two prompts every step uses for one instance: the GT box, and one positive click at the point of the
    mask that lies farthest from its border."""
    return {"box": {"box": inst["box_xyxy"], "points": []},
            "point": {"box": None, "points": [(inst["point"][0], inst["point"][1], 1)]}}


def pack_prompt(family, prompt, h, w):
    """Prompt in original-image pixels -> (coords [N,2] in the 1024 x 1024 model frame, labels [N]) as float32.

    SAM 2: box corners get labels 2 / 3, then the clicks, then one padding point (label -1), as
    SAM2ImagePredictor does. EfficientSAM: same labels, padded with (-1, -1) / label -1 to 6 points."""
    pts = []
    if prompt.get("box") is not None:
        x0, y0, x1, y1 = prompt["box"]
        pts += [(x0, y0, 2), (x1, y1, 3)]
    pts += [tuple(p) for p in prompt["points"]]
    sx, sy = IMG_SIZE / w, IMG_SIZE / h
    coords = [[x * sx, y * sy] for x, y, _ in pts]
    labels = [float(l) for _, _, l in pts]
    if family == "sam2":
        coords.append([0.0, 0.0])
        labels.append(-1.0)
    else:
        while len(coords) < ESAM_MAX_POINTS:
            coords.append([-1.0, -1.0])
            labels.append(-1.0)
    return np.asarray(coords, np.float32), np.asarray(labels, np.float32)


def next_click(pred, gt):
    """Next simulated click (interactive protocol of steps 5-7): the point farthest from the border of the largest
    error region, positive if it is missed object, negative if it is false foreground; None for a perfect mask."""
    import cv2
    fn = np.logical_and(gt, ~pred)
    fp = np.logical_and(pred, ~gt)
    best = None
    for err, label in ((fn, 1), (fp, 0)):
        n, lab, st, _ = cv2.connectedComponentsWithStats(err.astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        area = st[k, cv2.CC_STAT_AREA]
        if best is None or area > best[0]:
            best = (area, lab == k, label)
    if best is None:
        return None
    region = np.pad(best[1].astype(np.uint8), 1)
    dt = cv2.distanceTransform(region, cv2.DIST_L2, 5)[1:-1, 1:-1]
    y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
    return (int(x), int(y), best[2])


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 1.0


class RefMasks:
    """Masks of the FP32 PyTorch run, bit-packed, used to score every later step against the baseline."""

    def __init__(self, model):
        self.path = REFS / f"{model}.npz"
        self.d = dict(np.load(self.path)) if self.path.exists() else None

    @staticmethod
    def key(ii, ai, kind):
        return f"{ii}_{ai}_{kind}"

    def get(self, ii, ai, kind, shape):
        if self.d is None:
            return None
        k = self.key(ii, ai, kind)
        if k not in self.d:
            return None
        return np.unpackbits(self.d[k])[: shape[0] * shape[1]].reshape(shape).astype(bool)

    @staticmethod
    def save(model, masks):
        REFS.mkdir(exist_ok=True)
        np.savez_compressed(REFS / f"{model}.npz", **{k: np.packbits(v.reshape(-1)) for k, v in masks.items()})


# ---------------------------------------------------------------- results

def median(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def write_result(rec, name=None):
    """Appends one line to results/results.jsonl (RESULTS_FILE overrides the name, used for smoke tests)."""
    name = name or os.environ.get("RESULTS_FILE", "results.jsonl")
    RESULTS.mkdir(exist_ok=True)
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), **rec}
    with open(RESULTS / name, "a") as f:
        f.write(json.dumps(rec) + "\n")
    print("RESULT " + json.dumps(rec), flush=True)


def max_rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def ram_used_mb():
    m = {}
    for line in open("/proc/meminfo"):
        k, v = line.split(":")
        m[k] = int(v.split()[0])
    return (m["MemTotal"] - m["MemAvailable"]) / 1024


def ram_available_mb():
    for line in open("/proc/meminfo"):
        if line.startswith("MemAvailable"):
            return int(line.split()[1]) / 1024


def file_mb(path):
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def Tegra(interval_ms=100):
    """System monitor for the timed runs: tegrastats on a Jetson, nvidia-smi on a discrete GPU (same interface)."""
    import shutil
    return TegraStats(interval_ms) if shutil.which("tegrastats") else NvSmi(interval_ms)


class TegraStats:
    """Runs tegrastats in the background. RAM is system memory in use (CPU and GPU share it on Jetson).
    Same helper as ../04-llm-speed-ladder/common.py."""
    RE_RAM = re.compile(r"RAM (\d+)/(\d+)MB")
    RE_GPU = re.compile(r"GR3D_FREQ (\d+)%")
    RE_VIN = re.compile(r"VDD_IN (\d+)mW")
    RE_CG = re.compile(r"VDD_CPU_GPU_CV (\d+)mW")

    def __init__(self, interval_ms=100):
        self.samples = []   # (t, ram_mb, gpu_pct, vin_mw, cpugpu_mw)
        self.baseline_ram = ram_used_mb()
        self.proc = subprocess.Popen(["tegrastats", "--interval", str(interval_ms)], stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True)
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        self.marks = {}
        self._settle()

    def _settle(self, quiet_mb=40, quiet_s=2.0, max_s=30.0):
        """Wait until the tegrastats RAM figure stays within quiet_mb for quiet_s and use that as the idle
        baseline (memory freed by the previous process can take a few seconds to show up as free)."""
        t0 = time.time()
        while time.time() - t0 < max_s:
            time.sleep(0.5)
            now = time.time()
            s = [x[1] for x in self.samples if x[0] >= now - quiet_s]
            if now - t0 >= quiet_s and len(s) >= 5 and max(s) - min(s) <= quiet_mb:
                break
        s = [x[1] for x in self.samples if x[0] >= time.time() - quiet_s] or [ram_used_mb()]
        self.baseline_ram = min(s)

    def _read(self):
        for line in self.proc.stdout:
            t = time.time()
            try:
                ram = int(self.RE_RAM.search(line).group(1))
                gpu = int(self.RE_GPU.search(line).group(1))
                vin = int(self.RE_VIN.search(line).group(1))
                cg = int(self.RE_CG.search(line).group(1))
            except AttributeError:
                continue
            self.samples.append((t, ram, gpu, vin, cg))

    def window_t(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        return {
            "gpu_util_pct": round(statistics.mean(x[2] for x in s), 1),
            "power_in_w": round(statistics.mean(x[3] for x in s) / 1000, 2),
            "power_cpu_gpu_w": round(statistics.mean(x[4] for x in s) / 1000, 2),
            "n_samples": len(s),
        }

    def peak_ram_mb(self):
        return max(x[1] for x in self.samples) if self.samples else None

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def summary(self):
        peak = self.peak_ram_mb()
        return {"peak_ram_used_mb": peak, "idle_ram_used_mb": round(self.baseline_ram),
                "peak_ram_delta_mb": round(peak - self.baseline_ram) if peak else None}


class NvSmi:
    """The discrete-GPU counterpart of TegraStats: GPU load, board power and memory from nvidia-smi every 100 ms.
    RAM is host memory in use (/proc/meminfo); GPU memory is the device memory in use by this process (sampled
    from `nvidia-smi --query-compute-apps` every 0.5 s), which on a discrete GPU is the number to compare."""

    def __init__(self, interval_ms=100):
        self.samples = []   # (t, ram_mb, gpu_pct, power_mw, gpu_mem_used_mb)
        self.proc_mem = []  # (t, this process's device memory in MB)
        self.baseline_ram = ram_used_mb()
        self.pid = os.getpid()
        self.proc = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=utilization.gpu,power.draw,memory.used", "--format=csv,noheader,nounits",
             f"-lms={interval_ms}"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self._stop = False
        self.th = threading.Thread(target=self._read, daemon=True)
        self.th.start()
        self.th2 = threading.Thread(target=self._poll_proc, daemon=True)
        self.th2.start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                u, pw, mem = [x.strip() for x in line.split(",")]
                self.samples.append((time.time(), ram_used_mb(), int(u), float(pw) * 1000, float(mem)))
            except ValueError:
                continue

    def _poll_proc(self):
        while not self._stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
                for line in out.splitlines():
                    pid, mb = [x.strip() for x in line.split(",")]
                    if int(pid) == self.pid:
                        self.proc_mem.append((time.time(), float(mb)))
            except Exception:
                pass
            time.sleep(0.5)

    def window_t(self, t0, t1):
        s = [x for x in self.samples if t0 <= x[0] <= t1]
        if not s:
            return {}
        return {"gpu_util_pct": round(statistics.mean(x[2] for x in s), 1),
                "power_in_w": round(statistics.mean(x[3] for x in s) / 1000, 2), "n_samples": len(s)}

    def peak_ram_mb(self):
        return max(x[1] for x in self.samples) if self.samples else None

    def close(self):
        self._stop = True
        self.proc.terminate()
        try:
            self.proc.wait(2)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def summary(self):
        peak = self.peak_ram_mb()
        return {"peak_ram_used_mb": round(peak) if peak else None, "idle_ram_used_mb": round(self.baseline_ram),
                "peak_ram_delta_mb": round(peak - self.baseline_ram) if peak else None,
                "gpu_mem_proc_peak_mb": max((m for _, m in self.proc_mem), default=None),
                "gpu": "discrete (nvidia-smi)"}
