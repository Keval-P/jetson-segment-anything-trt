# Segment Anything on Jetson Orin Nano: from PyTorch down to TensorRT and custom CUDA kernels

Promptable segmentation (click a point or draw a box, get the object's mask) with four small models, SAM 2.1
tiny and small and EfficientSAM ViT-Ti and ViT-S, on a Jetson Orin Nano 8 GB. The same images and the same prompts
go through six steps, each one closer to the hardware: PyTorch, ONNX Runtime, native TensorRT (FP16 and INT8),
TensorRT with hand-written CUDA pre/post-processing and no PyTorch at all, an interactive loop that encodes each
image once and only reruns the decoder per click, CUDA graphs and batched prompts for the decoder, and finally
(EfficientSAM only) a pure CUDA engine: the whole network in hand-written kernels, with no TensorRT, PyTorch or
ONNX Runtime at inference, measured against the other runtimes on the same GPU. Every step is measured the same way: encoder and decoder latency, end-to-end latency, memory, GPU load, power,
and mask quality against both the COCO ground truth and the FP32 PyTorch masks.

## Improvements

| Metric | Step 1: PyTorch FP32 | Best result | Improvement |
|---|---|---|---|
| EfficientSAM-S, one image + one prompt, end to end | 903.2 ms | 65.1 ms (TensorRT FP16 + CUDA kernels) | **13.9×** |
| EfficientSAM-Ti, end to end | 430.1 ms | 31.7 ms (TensorRT FP16 + CUDA kernels) | **13.6×** |
| SAM 2.1 small, end to end | 430.9 ms | 82.7 ms (TensorRT INT8 encoder + CUDA kernels) | **5.2×** |
| SAM 2.1 tiny, end to end | 364.2 ms | 73.2 ms (TensorRT FP16 + CUDA kernels) | **5.0×** |
| SAM 2.1 small, decoder for one prompt | 17.71 ms | 4.59 ms (TensorRT FP16) | **3.9×** |
| SAM 2.1 small, one more click on an image already seen | 83.91 ms (re-encode every click, TensorRT) | 4.47 ms (cached embedding + CUDA graph) | **18.8×** |
| Pre-processing (resize + normalise to 1024×1024) | 1.91 ms (PyTorch on the GPU) | 0.48 ms (one CUDA kernel, zero-copy input) | **4.0×** |
| Decoder throughput, EfficientSAM-Ti | 237 prompts/s (B=1) | 351 prompts/s (B=16, CUDA graph) | **1.48×** |
| Process memory (RSS), SAM 2.1 small | 2,637 MB | 1,865 MB (no PyTorch in the process) | **−29 %** |
| EfficientSAM-Ti, end to end, pure CUDA engine (step 7), Jetson | 430.1 ms | 41.4 ms (TensorRT FP16 + CUDA kernels: 31.7) | **10.4×** |
| EfficientSAM-Ti, process memory (RSS), Jetson | 2,067 MB | 399 MB (pure CUDA engine) | **−81 %** |
| EfficientSAM-Ti, end to end, RTX 3050 PC | 174.1 ms | 18.3 ms (pure CUDA, FP16-accumulate attention; TensorRT FP16 + CUDA kernels: 15.8) | **9.5×** |
| EfficientSAM-S, end to end, RTX 3050 PC | 354.3 ms | 41.8 ms (pure CUDA, FP16-accumulate attention; TensorRT FP16 + CUDA kernels: 30.4) | **8.5×** |
| EfficientSAM-Ti, decoder for one prompt, RTX 3050 PC | 6.57 ms | 1.58 ms (pure CUDA; TensorRT FP16: 1.78) | **4.2×** |
| EfficientSAM-Ti, GPU memory of the process, RTX 3050 PC | 612 MB | 222 MB (pure CUDA; TensorRT FP16 + CUDA kernels: 562) | **−64 %** |

Every fast configuration in this table keeps the masks: mIoU against the FP32 PyTorch masks is 99.0–99.8 % for
TensorRT and 99.8–99.96 % for the pure CUDA engine, and against the COCO ground truth it is within 0.15 points of
FP32 for box prompts. The TensorRT FP16 engines are faster than the pure CUDA engine on both GPUs (their encoder
is 1.2–1.7× faster); the pure CUDA engine has the fastest decoder on the PC, the masks closest to FP32 and the
smallest process.

Measured on a Jetson Orin Nano Super 8 GB developer kit, JetPack 7.2.1 (L4T R39.2.1, CUDA 13.2), power mode
MAXN_SUPER. Each timed configuration ran 3 times; the tables show the median. All raw numbers are in
`results/results.jsonl`; `report.py` turns them into `results/tables.md`, which is where every table below comes
from. Rows that were run but not kept (smoke tests, profiler runs, one build time that included waiting for the
GPU lock) are in `results/dropped_rows.jsonl` with the reason.

**One caveat about the board:** another, lighter job (an MQTT telemetry service) shared the Jetson during these
measurements. All heavy GPU work in both projects took a file lock (`flock ~/.gpu.lock`), so no two benchmarks
or engine builds ever overlapped, but the system-wide memory numbers move with whatever the other job was doing.
See the note under the main table.

The pure CUDA engine was also built and measured on an x86 PC with an RTX 3050 6 GB (Ampere, sm_86, CUDA 12.8
compiler, driver 580), next to PyTorch 2.11, ONNX Runtime 1.23.2 and TensorRT 10.16.1 runs of steps 1–6 on the
same GPU with the same scripts. Those raw numbers are in `results/pc_rtx3050/results.jsonl`, and
`tools/report_pc.py` turns them into `results/pc_rtx3050/tables.md`. On the PC, power and GPU memory come from
`nvidia-smi` instead of `tegrastats`.

<p>
<img src="images/sam2.1-small_228144.jpg" width="49%"> <img src="images/efficientsam-s_228144.jpg" width="49%">
</p>

*Left: SAM 2.1 small, right: EfficientSAM-S, both from the step-4 pipeline (TensorRT FP16 + CUDA kernels). In
each image the box prompts are on the left half and the one-click prompts (white dot) on the right. More in
`images/`; photo credits in the License section.*

## The steps

| Step | What runs | File |
|---|---|---|
| 1 | PyTorch 2.14.1 (CUDA 13.2), the models' own code, FP32 and FP16 (autocast) | `s1_pytorch.py` |
| 2 | ONNX Runtime 1.24.0: CUDA execution provider (FP32) and TensorRT execution provider (FP16), I/O binding on GPU tensors | `s2_ort.py` |
| 3 | TensorRT 10.16.2 engines built with `trtexec`: encoder FP16, FP32 decoder vs FP16 decoder, INT8 encoder two ways; pre/post still in PyTorch | `s3_trt.py`, `build_engines.sh`, `quantize_int8*.py` |
| 4 | Step 3 plus custom CUDA kernels for pre-processing, mask upscale + threshold + area/bbox, and connected components; CuPy buffers, no PyTorch in the process | `s4_cuda_kernels.py`, `gpu_pipeline.py`, `cuda/kernels.cu` |
| 5 | Interactive clicking: the encoder runs once per image, the embedding stays on the GPU, each click is decoder + post only | `s5_interactive.py` |
| 6 | Step 5 with each click replayed as a CUDA graph; and batches of 1–16 prompts per decoder call, with and without graphs | `s5_interactive.py --graph`, `s6_batch.py` |
| 7 | EfficientSAM only: the pure CUDA engine, a C++/CUDA library with hand-written kernels for pre-processing, encoder, prompt encoder, decoder and post-processing; no TensorRT, cuDNN, PyTorch or ONNX Runtime | `s7_pure_cuda.py`, `pure_cuda/` |

The models:

| Name here | Model | Checkpoint | Encoder |
|---|---|---|---|
| sam2.1-tiny | SAM 2.1 Hiera-T | `sam2.1_hiera_tiny.pt` (Meta, dl.fbaipublicfiles.com) | Hiera, multi-scale (3 outputs) |
| sam2.1-small | SAM 2.1 Hiera-S | `sam2.1_hiera_small.pt` | Hiera, multi-scale |
| efficientsam-ti | EfficientSAM ViT-Ti | `efficient_sam_vitt.pt` (from the EfficientSAM repository) | plain ViT, one output |
| efficientsam-s | EfficientSAM ViT-S | `efficient_sam_vits.pt` | plain ViT |

All checkpoints are ungated downloads. Only the image-prompt path is used (SAM 2.1's video memory is not part of
this project).

### Method

- **Data:** 50 images from COCO val2017, up to 4 instances each (not crowd, mask area ≥ 2,000 px), chosen with a
  fixed seed: 149 objects. `s0_prepare_data.py` writes the selection to `data/subset.json` (kept in the folder)
  and downloads the images.
- **Prompts:** every object gets a box prompt (its COCO box) and a one-click point prompt (the mask pixel farthest
  from the mask border). That is 298 prompts per run, identical in every step and for every model.
- **Pre-processing** as in the official predictors: resize to 1024×1024 (stretched, not padded), ImageNet
  mean/std. Masks come out of the decoder as 256×256 logits and are upscaled to the image size (bilinear for SAM
  2.1, bicubic for EfficientSAM, as in their code) and thresholded at 0.
- **Mask choice:** SAM 2.1 returns one mask for box prompts and picks the best of three for a single click, with
  its stability fallback; EfficientSAM always returns three and the one with the highest predicted IoU is taken.
  This logic is inside the exported decoder, so every runtime makes the same choice.
- **The exported modules are checked against the official predictors** (`tools/check_parity.py`, FP32, first 10
  images): mean mask IoU ≥ 0.99998 and min ≥ 0.9995 for all four models (table at the end of
  `results/tables.md`).
- **Timings:** encoder = once per image; decoder = one prompt (median over all 298); end-to-end =
  pre-processing + encoder + decoder + post-processing for the first prompt of an image, with a GPU sync
  between the parts. Warm-up on the first image is excluded.
- **Quality:** mIoU (%) against the COCO masks, separately for box and point prompts, and mIoU against the masks
  of PyTorch FP32 for the same model ("vs FP32"), which isolates what a runtime or precision change does.
- **Power, GPU load and memory** come from `tegrastats` sampled every 100 ms during the timed runs. Power is the
  board input (VDD_IN).

## Results

### Main table

Median of 3 runs. Latency in ms. Peak RAM is the system memory in use above the idle level measured just before
the run; process RSS is the benchmark process's own peak. "vs FP32" is mIoU against the PyTorch FP32 masks.

| Step | Model | Precision | Pre | Encoder | Decoder | Post | CC | End-to-end | Peak RAM MB | RSS MB | GPU % | Power W | mIoU GT box | mIoU GT point | vs FP32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. PyTorch | sam2.1-tiny | fp32 | 1.93 | 343.2 | 17.79 | 0.24 | – | 364.2 | 570 | 2,568 | 93 | 17.9 | 82.20 | 51.97 | – |
| 1. PyTorch | sam2.1-tiny | fp16 | 1.92 | 129.9 | 21.33 | 0.27 | – | 153.9 | 1,472 | 2,519 | 72 | 14.8 | 82.20 | 51.97 | 99.95 |
| 1. PyTorch | sam2.1-small | fp32 | 1.91 | 410.4 | 17.71 | 0.23 | – | 430.9 | 1,626 | 2,637 | 94 | 18.0 | 81.85 | 58.85 | – |
| 1. PyTorch | sam2.1-small | fp16 | 1.92 | 146.6 | 21.48 | 0.27 | – | 170.7 | 871 | 2,643 | 76 | 15.2 | 81.87 | 58.84 | 99.92 |
| 1. PyTorch | efficientsam-ti | fp32 | 1.92 | 410.3 | 16.46 | 0.71 | – | 430.1 | 700 | 2,067 | 95 | 17.4 | 79.80 | 44.45 | – |
| 1. PyTorch | efficientsam-ti | fp16 | 1.94 | 251.5 | 19.62 | 0.78 | – | 274.4 | 951 | 2,295 | 83 | 14.8 | 79.75 | 44.45 | 99.89 |
| 1. PyTorch | efficientsam-s | fp32 | 1.93 | 883.3 | 16.53 | 0.71 | – | 903.2 | 687 | 2,467 | 97 | 18.2 | 81.81 | 54.61 | – |
| 1. PyTorch | efficientsam-s | fp16 | 1.96 | 506.3 | 19.18 | 0.77 | – | 528.8 | 1,068 | 2,649 | 89 | 15.4 | 81.81 | 54.60 | 99.95 |
| 2. ORT CUDA EP | sam2.1-tiny | fp32 | 1.97 | 256.7 | 13.32 | 0.27 | – | 272.8 | 2,029 | 3,952 | 94 | 19.0 | 82.22 | 51.97 | 99.96 |
| 2. ORT TensorRT EP | sam2.1-tiny | fp16 | 1.96 | 65.3 | 5.03 | 0.26 | – | 72.8 | 908 | 2,687 | 88 | 18.7 | 82.18 | 51.96 | 99.76 |
| 2. ORT CUDA EP | sam2.1-small | fp32 | 1.97 | 320.1 | 13.36 | 0.26 | – | 336.4 | 2,180 | 3,964 | 95 | 19.0 | 81.85 | 58.85 | 99.98 |
| 2. ORT TensorRT EP | sam2.1-small | fp16 | 1.98 | 74.9 | 5.09 | 0.27 | – | 82.5 | 2,402 | 4,544 | 92 | 19.0 | **71.60** | **47.16** | **76.48** |
| 2. ORT TensorRT EP, layer norm FP32 | sam2.1-small | fp16 | 1.97 | 75.5 | 5.09 | 0.26 | – | 83.2 | 2,504 | 4,470 | 92 | 19.0 | 81.85 | 59.22 | 99.42 |
| 2. ORT CUDA EP | efficientsam-ti | fp32 | 1.97 | 182.9 | 11.19 | 0.71 | – | 197.1 | 1,662 | 2,912 | 95 | 19.3 | 79.80 | 44.46 | 99.97 |
| 2. ORT TensorRT EP | efficientsam-ti | fp16 | 1.92 | 27.2 | 4.32 | 0.68 | – | 34.2 | 2,245 | 4,263 | 90 | 16.7 | 79.94 | 45.16 | 99.05 |
| 2. ORT CUDA EP | efficientsam-s | fp32 | 1.99 | 379.1 | 11.18 | 0.73 | – | 393.5 | 2,370 | 4,039 | 96 | 20.0 | 81.81 | 54.51 | 99.86 |
| 2. ORT TensorRT EP | efficientsam-s | fp16 | 1.92 | 60.4 | 4.28 | 0.68 | – | 67.4 | 2,698 | 4,322 | 94 | 17.9 | 81.85 | 54.21 | 99.37 |
| 3. TensorRT | sam2.1-tiny | enc fp16 / dec fp32 | 1.95 | 67.9 | 7.96 | 0.24 | – | 78.3 | 658 | 2,456 | 91 | 18.5 | 82.19 | 51.97 | 99.82 |
| 3. TensorRT | sam2.1-tiny | enc fp16 / dec fp16 | 1.96 | 67.8 | 4.90 | 0.26 | – | 75.2 | 316 | 2,104 | 89 | 18.8 | 82.18 | 51.97 | 99.75 |
| 3. TensorRT | sam2.1-small | enc fp16 / dec fp32 | 1.97 | 77.6 | 7.98 | 0.26 | – | 88.1 | 693 | 2,512 | 92 | 18.8 | 81.79 | 58.85 | 99.76 |
| 3. TensorRT | sam2.1-small | enc fp16 / dec fp16 | 1.97 | 77.5 | 4.96 | 0.26 | – | 84.9 | 357 | 2,198 | 90 | 19.0 | 81.91 | 59.22 | 99.50 |
| 3. TensorRT | efficientsam-ti | enc fp16 / dec fp32 | 1.93 | 27.1 | 7.18 | 0.68 | – | 37.0 | 272 | 2,067 | 92 | 16.9 | 79.81 | 44.77 | 99.53 |
| 3. TensorRT | efficientsam-ti | enc fp16 / dec fp16 | 1.93 | 27.0 | 4.23 | 0.69 | – | 34.0 | 296 | 1,841 | 89 | 16.8 | 79.93 | 45.16 | 99.04 |
| 3. TensorRT | efficientsam-s | enc fp16 / dec fp32 | 1.91 | 59.8 | 7.14 | 0.69 | – | 69.7 | 409 | 2,105 | 94 | 17.8 | 81.76 | 54.21 | 99.38 |
| 3. TensorRT | efficientsam-s | enc fp16 / dec fp16 | 1.91 | 59.8 | 4.20 | 0.68 | – | 66.9 | 332 | 1,877 | 93 | 17.9 | 81.85 | 54.21 | 99.37 |
| 4. TensorRT + CUDA kernels | sam2.1-tiny | enc fp16 / dec fp16 | 0.48 | 67.7 | 4.53 | 0.19 | 0.61 | 73.2 | 339 | 1,686 | 90 | 18.5 | 82.18 | 51.97 | 99.75 |
| 4. TensorRT + CUDA kernels | sam2.1-small | enc fp16 / dec fp16 | 0.48 | 78.1 | 4.59 | 0.19 | 0.63 | 83.6 | 417 | 1,865 | 92 | 19.1 | 81.90 | 59.22 | 99.49 |
| 4. TensorRT + CUDA kernels | efficientsam-ti | enc fp16 / dec fp16 | 0.47 | 26.9 | 4.02 | 0.22 | 0.57 | 31.7 | 240 | 1,453 | 91 | 16.1 | 79.93 | 45.16 | 99.03 |
| 4. TensorRT + CUDA kernels | efficientsam-s | enc fp16 / dec fp16 | 0.47 | 59.8 | 4.02 | 0.21 | 0.59 | 65.1 | 252 | 1,467 | 94 | 17.4 | 81.85 | 54.30 | 99.49 |

The INT8 rows of steps 3 and 4 are in the INT8 section below, and every row (including the ORT TensorRT EP with
FP32 layer norms for all four models) is in `results/tables.md`.

- **Pre** is resize + normalise; **Post** is upscale + threshold of one mask (+ area and bounding box in step 4);
  **CC** is the connected-component labelling of that mask plus the largest component's stats, step 4 only (it is
  not in the end-to-end number, which the earlier steps don't have either).
- **Point-prompt mIoU is low for every model** (44–59 %) because a single click is ambiguous: one point on a
  person's shirt can mean the shirt or the person. The interactive table shows what a second and third click do.
- **Memory:** "Peak RAM" is the honest system-wide number but it is noisy here: it includes anything the other job
  on the board allocated during the run, which is why some rows look odd (PyTorch FP32 for sam2.1-tiny at 570 MB
  next to FP16 at 1,472 MB). The process RSS is steadier and shows the trend: about 2.0–2.6 GB with PyTorch loaded,
  2.7–4.5 GB with ONNX Runtime (which also loads PyTorch here, for the pre/post-processing), 1.45–1.87 GB in step 4
  with no PyTorch. On Jetson the CPU and GPU share the 8 GB, and memory the GPU allocates is not fully counted in
  RSS, so take both columns as relative, not absolute.

### Speed-up ladder

Per model and step, the configuration with the lowest end-to-end latency among those whose masks agree with the
FP32 masks at ≥ 99 % mIoU.

| Model | Step | Configuration | Encoder ms | × | Decoder ms | × | End-to-end ms | × | vs FP32 |
|---|---|---|---|---|---|---|---|---|---|
| sam2.1-tiny | 1. PyTorch (baseline) | fp32 | 343.2 | 1.00× | 17.79 | 1.00× | 364.2 | 1.00× | (reference) |
| sam2.1-tiny | 1. PyTorch | fp16 | 129.9 | 2.64× | 21.33 | 0.83× | 153.9 | 2.37× | 99.95 |
| sam2.1-tiny | 2. ONNX Runtime | TensorRT EP fp16 | 65.3 | 5.26× | 5.03 | 3.53× | 72.8 | 5.00× | 99.76 |
| sam2.1-tiny | 3. TensorRT | enc int8 / dec fp16 | 67.4 | 5.09× | 4.89 | 3.64× | 75.0 | 4.86× | 99.73 |
| sam2.1-tiny | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 | 67.7 | 5.07× | 4.53 | 3.93× | 73.2 | 4.98× | 99.75 |
| sam2.1-small | 1. PyTorch (baseline) | fp32 | 410.4 | 1.00× | 17.71 | 1.00× | 430.9 | 1.00× | (reference) |
| sam2.1-small | 1. PyTorch | fp16 | 146.6 | 2.80× | 21.48 | 0.82× | 170.7 | 2.52× | 99.92 |
| sam2.1-small | 2. ONNX Runtime | TensorRT EP fp16, layer norm fp32 | 75.5 | 5.44× | 5.09 | 3.48× | 83.2 | 5.18× | 99.42 |
| sam2.1-small | 3. TensorRT | enc int8 / dec fp16 | 76.6 | 5.36× | 4.95 | 3.57× | 84.3 | 5.11× | 99.65 |
| sam2.1-small | 4. TensorRT + CUDA kernels | enc int8 / dec fp16 | 77.2 | 5.32× | 4.57 | 3.88× | 82.7 | 5.21× | 99.42 |
| efficientsam-ti | 1. PyTorch (baseline) | fp32 | 410.3 | 1.00× | 16.46 | 1.00× | 430.1 | 1.00× | (reference) |
| efficientsam-ti | 1. PyTorch | fp16 | 251.5 | 1.63× | 19.62 | 0.84× | 274.4 | 1.57× | 99.89 |
| efficientsam-ti | 2. ONNX Runtime | TensorRT EP fp16 | 27.2 | 15.11× | 4.32 | 3.81× | 34.2 | 12.59× | 99.05 |
| efficientsam-ti | 3. TensorRT | enc fp16 / dec fp16 | 27.0 | 15.17× | 4.23 | 3.89× | 34.0 | 12.64× | 99.04 |
| efficientsam-ti | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 | 26.9 | 15.25× | 4.02 | 4.09× | 31.7 | 13.57× | 99.03 |
| efficientsam-s | 1. PyTorch (baseline) | fp32 | 883.3 | 1.00× | 16.53 | 1.00× | 903.2 | 1.00× | (reference) |
| efficientsam-s | 1. PyTorch | fp16 | 506.3 | 1.74× | 19.18 | 0.86× | 528.8 | 1.71× | 99.95 |
| efficientsam-s | 2. ONNX Runtime | TensorRT EP fp16 | 60.4 | 14.63× | 4.28 | 3.87× | 67.4 | 13.40× | 99.37 |
| efficientsam-s | 3. TensorRT | enc fp16 / dec fp16 | 59.8 | 14.77× | 4.20 | 3.93× | 66.9 | 13.50× | 99.37 |
| efficientsam-s | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 | 59.8 | 14.76× | 4.02 | 4.11× | 65.1 | 13.87× | 99.49 |

The INT8 encoder of SAM 2.1 "wins" step 3/4 for both SAM models by 0.2–0.9 ms, which is within run-to-run noise;
see the INT8 section for why it is not really faster.

### Interactive clicking (steps 5 and 6)

The step-4 pipeline used the way a click-to-segment tool would: per object, click 1 is the interior point used
above, and clicks 2 and 3 go to the centre of the largest remaining error (a positive click if part of the object
is missing, a negative one if the mask spills over), the standard protocol for interactive segmentation. Clicks 2+
feed the previous low-resolution logits back as the mask input for SAM 2.1 (EfficientSAM has no mask input).
149 objects × 3 clicks per run. A click = prompt upload + decoder + mask upscale + connected components.

| Model | Variant | ms per click (median) | p90 | Encoder ms (once per image) | mIoU after click 1 | 2 | 3 | GPU % | Power W |
|---|---|---|---|---|---|---|---|---|---|
| sam2.1-tiny | re-encode every click | 73.90 | 75.19 | 69.2 | 51.97 | 76.03 | 82.88 | 94 | 20.0 |
| sam2.1-tiny | cached embedding | 5.73 | 6.92 | 69.6 | 51.97 | 76.03 | 82.88 | 71 | 16.5 |
| sam2.1-tiny | cached + CUDA graph | 4.46 | 5.76 | 68.4 | 51.97 | 76.03 | 82.88 | 73 | 16.5 |
| sam2.1-small | re-encode every click | 83.91 | 85.33 | 78.8 | 59.22 | 77.06 | 83.77 | 94 | 20.3 |
| sam2.1-small | cached embedding | 5.73 | 6.92 | 78.4 | 59.22 | 77.06 | 83.77 | 70 | 16.4 |
| sam2.1-small | cached + CUDA graph | 4.47 | 5.70 | 78.8 | 59.22 | 77.06 | 83.77 | 76 | 17.1 |
| efficientsam-ti | re-encode every click | 32.33 | 33.71 | 27.8 | 45.16 | 68.64 | 73.44 | 89 | 17.8 |
| efficientsam-ti | cached embedding | 4.98 | 6.32 | 27.8 | 45.16 | 68.64 | 73.44 | 65 | 14.0 |
| efficientsam-ti | cached + CUDA graph | 4.49 | 5.88 | 27.8 | 45.16 | 68.64 | 73.44 | 64 | 14.3 |
| efficientsam-s | re-encode every click | 65.54 | 67.30 | 60.6 | 54.30 | 70.53 | 75.27 | 93 | 18.9 |
| efficientsam-s | cached embedding | 4.96 | 6.94 | 60.6 | 54.30 | 70.53 | 75.27 | 72 | 15.3 |
| efficientsam-s | cached + CUDA graph | 4.51 | 6.47 | 60.8 | 54.30 | 70.53 | 75.27 | 74 | 15.4 |

- **Caching the embedding is the step that matters for interaction:** 6.5–15× less per click than re-encoding
  (7–19× with CUDA graphs; the smallest gain is for EfficientSAM-Ti, whose encoder is only 27 ms), with identical masks.
  At 4.5 ms a click, the board answers well inside one 60 Hz display frame.
- **CUDA graphs take another 0.5–1.3 ms off a click** (22 % for SAM 2.1, whose decoder has more small kernels;
  9–10 % for EfficientSAM). One graph is captured per prompt shape (SAM 2.1 grows its prompt by a point per
  click, EfficientSAM always pads to 6 points): 69 graphs for SAM 2.1, 23 for EfficientSAM over a run. Capturing
  happens inside the timed region, which is most of the p90.
- **SAM 2.1 is the better interactive model**: after 3 clicks it reaches 82.9–83.8 % mIoU against 73.4–75.3 %
  for EfficientSAM, mainly because it can refine its previous mask.

### Batched prompts (step 6)

Several one-click prompts on the same cached embedding in one decoder call, plus the upscale of all masks
(`s6_batch.py`). Excerpt; all batch sizes are in `results/tables.md`.

| Model | B | CUDA graph | ms per call | ms per prompt | prompts/s | mIoU vs B=1 | min IoU vs B=1 |
|---|---|---|---|---|---|---|---|
| sam2.1-tiny | 1 | no | 4.26 | 4.262 | 235 | – | – |
| sam2.1-tiny | 1 | yes | 3.72 | 3.724 | 269 | 100.00 | 100.00 |
| sam2.1-tiny | 16 | yes | 53.67 | 3.354 | 298 | 99.99 | 99.54 |
| sam2.1-small | 1 | no | 4.29 | 4.290 | 233 | – | – |
| sam2.1-small | 16 | yes | 53.67 | 3.355 | 298 | 99.99 | 99.84 |
| efficientsam-ti | 1 | no | 4.22 | 4.220 | 237 | – | – |
| efficientsam-ti | 16 | yes | 45.65 | 2.853 | 351 | 99.93 | 99.17 |
| efficientsam-s | 1 | no | 4.33 | 4.329 | 231 | – | – |
| efficientsam-s | 16 | yes | 45.87 | 2.867 | 349 | 99.73 | 63.46 |

- **Batching gains less than expected: 27–28 % more prompts per second at B=16 for SAM 2.1, 48–51 % for
  EfficientSAM.** The decoder's work grows with the number of prompts (each prompt is a full two-way transformer
  pass over the 64×64 embedding), so it stops being launch-bound quickly. For SAM 2.1, a CUDA graph at B=1 already
  gives about 60 % of what B=16 gives.
- **Batched masks match single-prompt masks** (mIoU 99.7–99.99 %), with one exception: one EfficientSAM-S prompt
  drops to 63 % IoU. EfficientSAM picks the best of three candidate masks by predicted IoU, and when two
  candidates score almost the same, FP16 rounding that differs between a batch-1 and a batch-16 kernel can flip
  the choice. The masks themselves are both valid answers for that click.

## Pure CUDA engine (step 7)

`pure_cuda/` runs EfficientSAM (ViT-Ti and ViT-S) from a uint8 image to a thresholded full-size mask with only
hand-written kernels: pre-processing straight into patch vectors, the 12-block ViT encoder (LayerNorm, tensor-core
GEMMs with fused epilogues, flash attention over the 4,096 tokens), the neck convolutions, the prompt encoder, the
two-way transformer decoder, the transposed-conv upscaling, the mask heads and the bicubic mask upscale. The
library links only the static CUDA runtime; Python (numpy + ctypes) is just the benchmark driver, and
`pure_cuda/build/sam_bench` runs the same chain from C++. The encoder and the decoder are each one CUDA graph over
preallocated buffers: one graph serves every image size and every prompt, because the sizes and the chosen mask
index live in device memory. How each kernel works is in `pure_cuda/README.md`.

Two choices are measured as ablations: **cuBLAS** in place of the engine's own GEMM (the same epilogues as a
separate kernel), and **FP16 accumulation inside the flash attention** (`--fa-f16acc`). The default engine
accumulates every matrix product in FP32.

### On the PC (RTX 3050 6 GB), against the other runtimes on the same GPU

Same 50 images and 298 prompts as everywhere else, median of 3 runs. GPU memory is the process's device memory
(nvidia-smi peak, CUDA context included); "vs FP32" is mIoU against the PyTorch FP32 masks of the PC.

| Model | Runtime | Encoder ms | Decoder ms | End-to-end ms | GPU mem MB | RSS MB | mIoU GT box | GT point | vs FP32 |
|---|---|---|---|---|---|---|---|---|---|
| efficientsam-ti | 1. PyTorch FP32 | 165.6 | 6.57 | 174.1 | 612 | 1,386 | 79.80 | 44.46 | (reference) |
| efficientsam-ti | 1. PyTorch FP16 | 106.5 | 5.32 | 113.8 | 604 | 1,626 | 79.75 | 44.45 | 99.89 |
| efficientsam-ti | 2. ONNX Runtime CUDA EP FP32 | 101.0 | 6.16 | 109.0 | 1,396 | 1,335 | 79.80 | 44.46 | 99.97 |
| efficientsam-ti | 2. ONNX Runtime TensorRT EP FP16 | 13.4 | 1.94 | 17.0 | 878 | 4,176 | 79.94 | 45.15 | 99.04 |
| efficientsam-ti | 4. TensorRT FP16 + CUDA kernels | **13.4** | 1.78 | **15.8** | 562 | 906 | 79.93 | 45.16 | 99.04 |
| efficientsam-ti | 7. pure CUDA | 20.7 | **1.58** | 23.0 | **222** | **254** | 79.80 | 44.45 | **99.96** |
| efficientsam-ti | 7. pure CUDA, FP16-accumulate attention | 16.3 | 1.61 | 18.3 | 222 | 254 | 79.80 | 44.45 | 99.95 |
| efficientsam-ti | 7. pure CUDA, cuBLAS GEMMs | 24.1 | 1.95 | 26.6 | 312 | 516 | 79.80 | 44.45 | 99.97 |
| efficientsam-ti | 7. pure CUDA, no CUDA graphs | 20.3 | 1.61 | 22.5 | 222 | 254 | 79.80 | 44.45 | 99.96 |
| efficientsam-s | 1. PyTorch FP32 | 345.7 | 6.62 | 354.3 | 1,064 | 1,365 | 81.81 | 54.61 | (reference) |
| efficientsam-s | 1. PyTorch FP16 | 216.4 | 5.15 | 223.5 | 1,054 | 1,614 | 81.85 | 54.60 | 99.93 |
| efficientsam-s | 2. ONNX Runtime CUDA EP FP32 | 209.7 | 6.17 | 217.5 | 2,546 | 1,392 | 81.81 | 54.51 | 99.86 |
| efficientsam-s | 2. ONNX Runtime TensorRT EP FP16 | 27.9 | 1.96 | 31.8 | 988 | 4,446 | 81.80 | 54.31 | 99.53 |
| efficientsam-s | 4. TensorRT FP16 + CUDA kernels | **28.0** | 1.83 | **30.4** | 608 | 890 | 81.80 | 54.20 | 99.42 |
| efficientsam-s | 7. pure CUDA | 47.3 | **1.62** | 49.4 | **274** | **288** | 81.77 | 54.51 | 99.77 |
| efficientsam-s | 7. pure CUDA, FP16-accumulate attention | 39.6 | 1.69 | 41.8 | 274 | 288 | 81.77 | 54.61 | **99.89** |
| efficientsam-s | 7. pure CUDA, cuBLAS GEMMs | 51.9 | 1.98 | 54.4 | 412 | 524 | 81.77 | 54.51 | 99.77 |
| efficientsam-s | 7. pure CUDA, no CUDA graphs | 46.9 | 1.67 | 49.0 | 274 | 288 | 81.77 | 54.51 | 99.77 |

Interactive clicks on the PC (protocol of steps 5/6, a click = prompt upload + decoder + upscale + connected
components): TensorRT + CUDA graph 1.91 ms (Ti) and 1.97 ms (S) per click, pure CUDA 1.84 and 1.97 ms; mIoU
after 3 clicks 73.42 / 75.28 with TensorRT and 73.50 / 75.10 with the pure CUDA engine. Step 3 (TensorRT with
PyTorch pre/post) and the full interactive table are in `results/pc_rtx3050/tables.md`.

### On the Jetson Orin Nano

The same library built for sm_87 on the board (CUDA 13.2, MAXN_SUPER), same protocol; the "vs FP32" reference is
the PyTorch FP32 masks of the PC run (the Jetson FP32 masks of step 1 agree with them on GT mIoU to 0.01 points).
Raw rows in `results/jetson_pure_cuda/`.

| Model | Runtime | Encoder ms | Decoder ms | End-to-end ms | RSS MB | Power W | mIoU GT box | GT point | vs FP32 | ms per click |
|---|---|---|---|---|---|---|---|---|---|---|
| efficientsam-ti | 4. TensorRT FP16 + CUDA kernels | **26.9** | 4.02 | **31.7** | 1,453 | 16.1 | 79.93 | 45.16 | 99.03 | 4.49 |
| efficientsam-ti | 7. pure CUDA | 36.8 | 4.03 | 41.4 | **399** | 17.6 | 79.80 | 44.45 | **99.96** | 5.08 |
| efficientsam-s | 4. TensorRT FP16 + CUDA kernels | **59.8** | 4.02 | **65.1** | 1,467 | 17.4 | 81.85 | 54.30 | 99.49 | 4.51 |
| efficientsam-s | 7. pure CUDA | 87.5 | 4.02 | 92.1 | **450** | 18.7 | 81.77 | 54.51 | **99.77** | 5.07 |

The pure CUDA engine's weights and buffers take 136 MB (Ti) and 188 MB (S) of device memory. FP16 accumulation in
the attention changes nothing on Orin (36.7 vs 36.8 ms for the Ti encoder): unlike the GeForce card, Orin's tensor
cores run FP16 with FP32 accumulation at full rate.

### Parity

Per layer against the official PyTorch modules in FP32 (`pure_cuda/check_layers.py`, 10 images, 64 prompts;
full table in `results/pc_rtx3050/tables.md`):

| | EfficientSAM-Ti | EfficientSAM-S |
|---|---|---|
| encoder blocks, worst cosine similarity | 0.999999 | 0.999997 |
| encoder blocks, worst max abs error / max abs value | 0.0037 | 0.0092 |
| image embedding (neck) cosine | 1.000000 | 1.000000 |
| decoder logits cosine, given the FP32 embedding (mean) | 1.000000 | 0.999845 |
| 256×256 mask IoU vs FP32, full chain, mean (min) | 99.98 % (99.81) | 98.99 % (63.57) |

The one low EfficientSAM-S mask is the best-of-three choice flipping between two candidates whose predicted IoU
is nearly equal (the same effect as in the batched decoder above), not drift in the logits: the predicted IoUs
themselves agree with FP32 to 0.2 %. Over the full 298
prompts the pure CUDA masks agree with FP32 at 99.96 % (Ti) and 99.77 % (S), against 99.04 % and 99.42 % for
TensorRT FP16 on the same GPU. `sam_bench --selftest` also checks the GEMM (max relative error 1.1e-6) and the
flash attention (4.1e-4; 3.3e-3 with FP16 accumulation) against reference kernels.

### Where the time goes, and what the ablations show

Encoder on the PC, eager run with an event between ops (`sam_bench --profile`), ms:

| Op | Ti | Ti, FP16-acc attention | S | S, FP16-acc attention |
|---|---|---|---|---|
| flash attention (12 layers) | 13.77 | 8.94 | 25.35 | 16.21 |
| QKV GEMM | 1.22 | – | 4.36 | – |
| fc1 GEMM + GELU | 1.89 | – | 6.23 | – |
| fc2 GEMM + residual | 1.57 | – | 5.94 | – |
| projection GEMM + residual | 0.88 | – | 1.80 | – |
| LayerNorm | 0.86 | – | 1.69 | – |
| neck | 0.79 | – | 0.88 | – |

- **Attention is more than half of the encoder, and its accumulator precision decides the gap to TensorRT on the
  PC.** GeForce Ampere runs FP16 tensor-core math with FP32 accumulation at half the rate of FP16 accumulation.
  Accumulating QKᵀ and each 64-key block of PV in FP16 (then adding into FP32) takes the attention from 13.8 to
  8.9 ms for Ti and from 25.3 to 16.2 ms for S, at 99.95 / 99.89 % mIoU against FP32, still above TensorRT's
  99.04 / 99.42 %. The GEMMs, which still accumulate in FP32, are the next place to look for the remaining
  16.3 vs 13.4 ms (Ti).
- **The decoder is faster than TensorRT's** (1.58 vs 1.78 ms on the PC; equal on the Jetson): 11 tokens make it a
  latency problem, and the engine precomputes everything that does not depend on the prompt (the first layer's
  projections of the image embedding) once per image, runs the token-side linear layers as one warp per output
  column, and only runs the hypernetwork of the mask it picks.
- **cuBLAS is slower inside the engine** (24.1 vs 20.7 ms encoder for Ti) although on its own it is the faster GEMM
  for most shapes (own GEMM / cuBLAS FP16 output: 0.78–1.30, table in `results/pc_rtx3050/tables.md`). The engine
  needs bias, GELU, residual adds and head-major scatters fused into the GEMM's store; with cuBLAS those become a
  second kernel and an FP32 round trip through memory.
- **CUDA graphs barely matter here** (22.5 ms without, 23.0 with, within noise): each encoder kernel runs for tens
  to hundreds of microseconds, so launch overhead is small; the graph's value is a click with no host work.
- **On the Jetson the GEMMs are the second problem.** Ti encoder there: attention 18.8 ms, GEMMs 14.7 ms, the rest
  3.6 ms (`results/jetson_pure_cuda/sam_bench.jsonl`). The GEMM tile sizes were chosen by measurement on the PC;
  Orin has 8 SMs against the RTX 3050's 18 and would need its own tile choice.

## Where the time goes

**One image, one prompt (step 4, SAM 2.1 small, 83.6 ms):** encoder 78.1 ms (93 %), decoder 4.59, pre 0.48,
post 0.19. Everything that is not the encoder is 6.6 % of the time. For EfficientSAM-Ti the encoder is 85 %
(26.9 of 31.7 ms).

**Inside the encoders** (TensorRT per-layer profile, `tools/profile_pipeline.sh`, raw files in `results/profile/`):

| Kind of layer | SAM 2.1 small (Hiera) | EfficientSAM-S (ViT) |
|---|---|---|
| linear / matrix multiply | 32 % | 23 % |
| layout: transpose / reshape / slice / window partition | 28 % | 1 % |
| attention (fused) | 17 % | 58 % |
| layer norm | 8 % | 6 % |
| convolution / pooling | 5 % | 3 % |
| resize (position-embedding interpolation) | 2 % (1.78 ms) | – |
| other | 7 % | 10 % |

The SAM 2.1 per-layer times add up to 91.6 ms against 77.4 ms of real GPU time because the engine runs layers on
4 auxiliary streams in parallel; the shares are still the useful part.

- **Hiera spends 28 % of its time moving data around**: windowed attention means partitioning the feature map into
  windows and back at every block, and TensorRT runs those as separate transpose / reshape / slice kernels. This is
  probably also why sam2.1-tiny takes only 12.5 % less time than small (67.8 vs 77.5 ms) although it has 12
  blocks against 16.
- **EfficientSAM is a plain ViT at 64×64 tokens**: global attention over 4,096 tokens per layer is 58 % of its
  time, done by TensorRT's fused attention kernel. It has no layout overhead at all.
- **A constant op that should not be there**: SAM 2.1 interpolates its position embedding to the feature size on
  every call (1.78 ms, a bicubic resize). The result depends only on the input size, so it could be folded into a
  constant at export time.

**Pipeline kernels** (Nsight Systems, SAM 2.1 small, per call, median): pre-processing 254 µs, mask upscale 47 µs
(bilinear; 87 µs bicubic for EfficientSAM), connected components 0.75 ms in four kernels, of which `cc_merge`
(the union-find pass) is 0.69 ms and the largest. It is also the only kernel with a long tail (up to 4.8 ms on
some masks, probably large ones where many threads chase the same root), and the obvious next thing to improve.

## INT8 and FP8 on the encoder

Two ways of making an INT8 encoder, both calibrated on 32 COCO val2017 images that are not in the evaluation set:

- **Implicit INT8** (`quantize_int8.py`): TensorRT's entropy calibrator, TensorRT picks INT8 where it is faster.
- **Explicit Q/DQ** (`quantize_int8_qdq.py`): NVIDIA ModelOpt inserts quantise/dequantise nodes into the PyTorch
  encoder (INT8 for every Linear and Conv, max calibration), exported to ONNX and built with `--fp16 --int8`.

| Model | Encoder FP16 ms | Implicit INT8 ms | vs FP32 | Q/DQ INT8 ms | vs FP32 | Engine MB FP16 / implicit / Q/DQ |
|---|---|---|---|---|---|---|
| sam2.1-tiny | 67.8 | 67.4 | 99.73 | 70.4 | **90.60** | 55 / 57 / 34 |
| sam2.1-small | 77.5 | 76.6 | 99.65 | 80.5 | **89.08** | 69 / 72 / 43 |
| efficientsam-ti | 27.0 | 26.9 | 97.92 | 28.1 | 95.28 | 18 / 18 / 12 |
| efficientsam-s | 59.8 | 60.1 | 98.78 | 57.3 | 97.26 | 49 / 50 / 28 |

(Step 3, TensorRT encoder with FP16 decoder and PyTorch pre/post; "vs FP32" is mIoU in % against the FP32 PyTorch
masks; the FP16 encoder is at 99.0–99.5.)

- **Implicit INT8 changes nothing**: same speed, same engine size. TensorRT's fused transformer blocks stay in FP16,
  so almost nothing is actually run in INT8, and what is costs a little accuracy for no time.
- **Explicit Q/DQ forces INT8 and makes SAM 2.1 slower and worse**: 3–4 % slower, and a 9–11 point drop in mIoU
  against FP32 (on point prompts the drop against ground truth is from 58.85 to 51.12 for sam2.1-small). The
  quantise/dequantise pairs break up the fused FP16 blocks, and on these small matrices the INT8 GEMMs do not win
  that back.
- **EfficientSAM-S is the only model where INT8 helps**: 4.2 % faster with Q/DQ (57.3 vs 59.8 ms) at 97.3 % mIoU
  against FP32 (97.66 % in step 4, end to end 61.9 vs 65.1 ms). Its encoder is dominated by large GEMMs inside
  global attention, where INT8 has the most to gain. Whether 3 ms is worth 2 points of mask agreement depends on
  the application; it is not in the speed-up ladder, which only keeps ≥ 99 %.
- **INT8 engines build slowly**: 6–9 minutes with calibration on the board against 1–3 minutes for FP16 (table in
  `results/tables.md`).
- **FP8 does not exist on this GPU.** `trtexec --fp16 --fp8` accepts the flag and builds, but the layer report shows
  94 layers in FP16, 1 in FP32 and 0 in FP8 (`results/fp8_check.json`): Orin is Ampere (sm_87) and has no FP8
  tensor cores.

## A precision trap in the ONNX Runtime TensorRT EP

The ONNX Runtime TensorRT execution provider in FP16 gave sam2.1-small masks that agree with FP32 at only 76.5 %
(GT box mIoU 71.6 instead of 81.9), while **the same ONNX file** built by `trtexec` in FP16 is at 99.5 %, and
sam2.1-tiny under the same EP is at 99.8 %. Setting the EP option `trt_layer_norm_fp32_fallback` (layer norms in
FP32, everything else FP16) brings it back to 99.42 % at the same speed (75.5 vs 74.9 ms for the encoder). The
other three models are unaffected either way. I did not narrow down which layer norm overflows; the lesson is to
check the masks of every FP16 build against FP32, not just the latency, because nothing else in the run hinted at
it.

## Checks on the custom kernels

- **Bit-exact with PyTorch** (`tools/check_kernels.py`, `results/kernel_check.json`): on 62 masks (16.8 million
  pixels) per upscale mode, the CUDA upscale + threshold kernel produces exactly the masks that PyTorch's
  `F.interpolate` + threshold produce: 0 pixels differ, for bilinear (SAM 2.1) and bicubic (EfficientSAM). The
  pre-processing kernel differs from PyTorch's by at most 2.4e-7 per value.
- **Connected components match OpenCV**: the component count and the largest component's area and bounding box agree
  with `cv2.connectedComponentsWithStats` (8-connectivity) on 100 % of the masks of every step-4 run.
- **No extra copies**: the decoded image is written once into pinned host memory, which the pre-processing kernel
  reads directly over the unified address space (no `cudaMemcpy`); encoder outputs, the decoder's input and
  output and the mask never leave the GPU unless the caller asks for them.

## Lessons learned

- **For one image and one prompt, the encoder is the whole problem.** It is 85–93 % of the end-to-end time after
  every optimisation. The custom pre/post kernels are 4× faster than PyTorch's, and still they saved only 1.3–2.3 ms
  end to end (step 3 → step 4) out of 32–85.
- **For interactive use, the cache is the whole answer.** Running the encoder once per image and only the decoder
  per click is 6.5–15× less per click than re-encoding, with identical masks. Every other optimisation here is
  measured in fractions of a millisecond next to it.
- **The ONNX Runtime TensorRT EP gets 98 % of the way with no TensorRT code.** Its encoder and decoder times are
  within 4 % of native TensorRT either way (it was even slightly faster on the SAM 2.1 encoders). What native
  TensorRT gave on top was control: explicit shape profiles, CUDA graphs, and a process without PyTorch (1.0–2.8 GB
  less RSS than the ONNX Runtime process, 0.3–0.4 GB less than TensorRT with PyTorch pre/post).
- **PyTorch FP16 slows the decoder down** (17.7 → 21.5 ms for SAM 2.1 small): the decoder is a long chain of
  small ops, Python and the autocast casts are the bottleneck, and FP16 adds casts. The encoder, which does real
  work per op, gets 1.6–2.8× faster.
- **INT8 does not pay on these encoders with TensorRT 10.16 on Orin.** Implicit calibration leaves the fused
  blocks in FP16; explicit Q/DQ breaks the fusion and costs accuracy. Only the GEMM-heavy EfficientSAM-S got a
  small gain. Small vision transformers at this resolution are FP16 territory here.
- **Check accuracy after every precision change, per model.** One model out of four lost 23 points of mask
  agreement under one runtime's FP16 and nothing else in the logs showed it.
- **CUDA graphs and state don't mix casually.** TensorRT needs one normal run of a new shape before it can be
  captured, and that warm-up run of the click body updated the "previous logits" buffer, so the captured graph
  started from the wrong mask. The fix was to keep the stateful copy (logits → next mask input) outside the
  graph. The rows from the buggy version are in `results/dropped_rows.jsonl`.
- **A hand-written engine can beat TensorRT where the work is small and lose where it is big.** The pure CUDA
  decoder is faster than TensorRT's because it can skip work TensorRT cannot know is skippable (prompt-independent
  projections, the two unused mask heads); the encoder is 1.2–1.7× slower because TensorRT's attention and GEMM
  kernels are tuned per GPU and use FP16 accumulation where it pays. In exchange the process is small (250–450 MB RSS,
  220–270 MB of GPU memory on the PC) and its masks are closer to FP32 than any FP16 TensorRT build here.
- **Accumulator precision is a speed setting on GeForce cards and not on Orin.** The same FP16-accumulate change
  made the PC's attention 35–36 % faster and did nothing on the Jetson.
- **Build times in a shared queue need the tool's own number.** The first engine-build times included waiting for
  the GPU lock; the times in the tables come from `trtexec`'s "Engine built in" line instead
  (`tools/fix_build_times.py`).
- **Memory tools can break the board before the model does.** ModelOpt's ONNX-level INT8 quantisation reached
  6.6 GB of RSS on SAM 2.1 before it was stopped; quantising the PyTorch module instead and exporting the result
  needed a fraction of that.

## Blocked or not run

| What | Why |
|---|---|
| EfficientViT-SAM | optional in the plan; not attempted |
| FP8 encoder | Orin (Ampere, sm_87) has no FP8 tensor cores; TensorRT builds the engine but runs every layer in FP16 or FP32 (`results/fp8_check.json`) |
| ModelOpt INT8 quantisation of the ONNX file | stopped at 6.6 GB RSS, to keep at least 1.5 GB free for the other job on the board. Replaced by ModelOpt quantisation of the PyTorch encoder (`quantize_int8_qdq.py`) |
| INT8 decoder | not attempted: the decoder is 4–5 ms and launch/latency-bound, not compute-bound |
| SAM 2.1 base+ and large | not in scope (small models for an 8 GB board) |
| MobileSAM, FastSAM | excluded by choice of model sources |
| SAM 2.1 in the pure CUDA engine | not done: step 7 covers EfficientSAM-Ti and -S only (the Hiera encoder and SAM 2.1's decoder with its mask input are not written) |
| Pure CUDA GEMM tiles for Orin | not done: the tile choice was measured on the RTX 3050 and used as is on the Jetson |

## Running it

```bash
# on the Jetson, in this folder; needs PyTorch with CUDA, TensorRT, ONNX Runtime GPU and CuPy in the base Python
# (the measurements used PyTorch 2.14.1, TensorRT 10.16.2, ONNX Runtime 1.24.0, CuPy 13.6.0, Python 3.12)
./s0_prepare_models.sh            # venv, SAM 2 and EfficientSAM code, checkpoints, COCO annotations
venv/bin/python s0_prepare_data.py   # the 50-image subset (data/subset.json) and the calibration images
./run_all.sh                      # every step for every model, then results/tables.md
```

- `run_all.sh` takes every heavy job under `flock ~/.gpu.lock`, so it can share a board with other GPU jobs that
  do the same. A full run takes several hours, most of it in engine builds and INT8 calibration.
  `MODELS=efficientsam-ti ./run_all.sh` runs one model.
- Each step can also be run alone, e.g. `venv/bin/python s4_cuda_kernels.py --model sam2.1-small --enc fp16 --dec
  fp16 --limit 5` for a quick look.
- `tools/profile_pipeline.sh <model>` writes the Nsight Systems kernel summary and the TensorRT per-layer profile.
- Not part of the folder: `models/` (checkpoints, 465 MB), `third_party/` (model code, 571 MB), `engines/` (ONNX
  files and TensorRT engines, about 2 GB for all four models), `data/coco/` and `refs/` (the FP32 reference
  masks), and the pure CUDA weight files (`*.bin`, 36 MB for Ti, 71 MB for S); all are rebuilt by the scripts.

On an x86 PC with an NVIDIA GPU, the pure CUDA engine and the baselines on the same GPU (`results/pc_rtx3050/`):

```bash
cmake -S pure_cuda -B pure_cuda/build -DCMAKE_BUILD_TYPE=Release && cmake --build pure_cuda/build -j 3
cmake -S pure_cuda -B pure_cuda/build_cublas -DSAM_CUBLAS_ABLATION=ON -DCMAKE_BUILD_TYPE=Release
cmake --build pure_cuda/build_cublas -j 3
export SAM_MODELS=models SAM_RESULTS=results/pc_rtx3050 WEIGHTS_DIR=pure_cuda/build BUILD=pure_cuda/build \
       BUILD_CUBLAS=pure_cuda/build_cublas PY=python
tools/run_pc_rtx3050.sh baselines efficientsam-ti   # steps 1-6 (PyTorch, ONNX Runtime, TensorRT FP16)
tools/run_pc_rtx3050.sh purecuda efficientsam-ti    # weight export, sam_bench, per-layer parity, step 7 and ablations
python tools/report_pc.py                           # results/pc_rtx3050/tables.md
```

- The TensorRT engines on the PC are built with the TensorRT Python API (`tools/build_engines_pyapi.py`), the same
  settings as `build_engines.sh`.
- The pure CUDA engine alone needs only CMake, the CUDA toolkit and PyTorch on the CPU for the one-time weight
  export; see `pure_cuda/README.md`. CMake builds for sm_86 (RTX 30xx) and sm_87 (Jetson Orin).

## Files

| Path | What |
|---|---|
| `common.py` | models, data, prompts, IoU, reference masks, `tegrastats` (Jetson) or `nvidia-smi` (PC) monitor, result writer |
| `models.py` | the exportable encoder / decoder wrappers for both model families |
| `bench.py` | the timing loop shared by steps 1–4, PyTorch pre/post-processing |
| `s0_prepare_models.sh`, `s0_prepare_data.py` | setup and the evaluation subset |
| `s1_pytorch.py` … `s6_batch.py` | the steps |
| `export_onnx.py`, `build_engines.sh`, `trt_common.py` | ONNX export (with checks), engine builds, TensorRT runner |
| `quantize_int8.py`, `quantize_int8_qdq.py` | the two INT8 encoders |
| `gpu_pipeline.py`, `cuda/kernels.cu` | the PyTorch-free pipeline and its CUDA kernels |
| `pure_cuda/` | the pure CUDA engine: weight export, CUDA sources, CMake build, C++ benchmark, ctypes binding, per-layer parity check |
| `s7_pure_cuda.py` | step 7: the pure CUDA engine on the benchmark and in the interactive protocol |
| `tools/run_pc_rtx3050.sh`, `tools/build_engines_pyapi.py`, `tools/pc_extras.py`, `tools/report_pc.py` | the PC runs, TensorRT builds with the Python API, and `results/pc_rtx3050/tables.md` |
| `tools/` | parity and kernel checks, profiling, result images |
| `report.py` | `results/results.jsonl` → `results/tables.md` |
| `results/` | raw results, tables, dropped rows, engine builds, checks, profiles; `pc_rtx3050/` (the PC runs) and `jetson_pure_cuda/` (step 7 on the Jetson) |
| `data/subset.json` | the 50 images, 149 objects and their prompts |
| `images/` | result images and their credits |

## License

The code in this folder is under the MIT license (`LICENSE`).

- **Models:** no weights are included. SAM 2.1 (code and checkpoints, Meta) and EfficientSAM (code and
  checkpoints) are both under the Apache License 2.0; `s0_prepare_models.sh` downloads them from their official
  sources.
- **Data:** `data/subset.json` contains COCO val2017 annotations, which are under CC BY 4.0 (COCO Consortium). The
  COCO images are downloaded from their Flickr sources, each under its own Flickr licence.
- **Result images:** the overlays in `images/` are made from three COCO val2017 photos published on Flickr under
  CC BY 2.0 ("Attribution License"): 000000228144 (http://farm4.staticflickr.com/3800/9678757658_774e298ba2_z.jpg),
  000000563349 (http://farm6.staticflickr.com/5171/5588983985_fcf49f0d7b_z.jpg) and 000000111207
  (http://farm5.staticflickr.com/4143/4786676935_209abc2a42_z.jpg). The masks and markers were drawn over them.
  See `images/CREDITS.txt`.
