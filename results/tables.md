## Main table (median of 3 runs over 50 images / 298 prompts)

Latency in ms. Encoder = once per image. Decoder = one prompt (median over 149 box + 149 point prompts). Post = mask upscale to the image size + threshold (+ area / bbox in step 4). CC = connected components of the mask (step 4 only). End-to-end = pre + encoder + decoder + post for the first prompt of an image. Peak RAM = system memory in use above idle during the run (MB). mIoU in %: against the COCO GT masks (box / point prompts) and against the FP32 PyTorch masks.

| Step | Model | Precision | Variant | Pre | Encoder | Decoder | Post | CC | End-to-end | Peak RAM | Process RSS | GPU % | Power W | mIoU GT box | mIoU GT point | mIoU vs FP32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. PyTorch | sam2.1-tiny | fp32 | eager | 1.93 | 343.2 | 17.79 | 0.24 | – | 364.2 | 570 | 2,568 | 93 | 17.9 | 82.20 | 51.97 | – |
| 1. PyTorch | sam2.1-tiny | fp16 | eager | 1.92 | 129.9 | 21.33 | 0.27 | – | 153.9 | 1,472 | 2,519 | 72 | 14.8 | 82.20 | 51.97 | 99.95 |
| 1. PyTorch | sam2.1-small | fp32 | eager | 1.91 | 410.4 | 17.71 | 0.23 | – | 430.9 | 1,626 | 2,637 | 94 | 18.0 | 81.85 | 58.85 | – |
| 1. PyTorch | sam2.1-small | fp16 | eager | 1.92 | 146.6 | 21.48 | 0.27 | – | 170.7 | 871 | 2,643 | 76 | 15.2 | 81.87 | 58.84 | 99.92 |
| 1. PyTorch | efficientsam-ti | fp32 | eager | 1.92 | 410.3 | 16.46 | 0.71 | – | 430.1 | 700 | 2,067 | 95 | 17.4 | 79.80 | 44.45 | – |
| 1. PyTorch | efficientsam-ti | fp16 | eager | 1.94 | 251.5 | 19.62 | 0.78 | – | 274.4 | 951 | 2,295 | 83 | 14.8 | 79.75 | 44.45 | 99.89 |
| 1. PyTorch | efficientsam-s | fp32 | eager | 1.93 | 883.3 | 16.53 | 0.71 | – | 903.2 | 687 | 2,467 | 97 | 18.2 | 81.81 | 54.61 | – |
| 1. PyTorch | efficientsam-s | fp16 | eager | 1.96 | 506.3 | 19.18 | 0.77 | – | 528.8 | 1,068 | 2,649 | 89 | 15.4 | 81.81 | 54.60 | 99.95 |
| 2. ONNX Runtime | sam2.1-tiny | fp32 | cuda_ep | 1.97 | 256.7 | 13.32 | 0.27 | – | 272.8 | 2,029 | 3,952 | 94 | 19.0 | 82.22 | 51.97 | 99.96 |
| 2. ONNX Runtime | sam2.1-tiny | fp16 | trt_ep | 1.96 | 65.3 | 5.03 | 0.26 | – | 72.8 | 908 | 2,687 | 88 | 18.7 | 82.18 | 51.96 | 99.76 |
| 2. ONNX Runtime | sam2.1-tiny | fp16 | trt_ep_lnfp32 | 1.97 | 65.0 | 5.11 | 0.26 | – | 72.8 | 2,541 | 4,409 | 85 | 18.6 | 82.18 | 51.96 | 99.76 |
| 2. ONNX Runtime | sam2.1-small | fp32 | cuda_ep | 1.97 | 320.1 | 13.36 | 0.26 | – | 336.4 | 2,180 | 3,964 | 95 | 19.0 | 81.85 | 58.85 | 99.98 |
| 2. ONNX Runtime | sam2.1-small | fp16 | trt_ep | 1.98 | 74.9 | 5.09 | 0.27 | – | 82.5 | 2,402 | 4,544 | 92 | 19.0 | 71.60 | 47.16 | 76.48 |
| 2. ONNX Runtime | sam2.1-small | fp16 | trt_ep_lnfp32 | 1.97 | 75.5 | 5.09 | 0.26 | – | 83.2 | 2,504 | 4,470 | 92 | 19.0 | 81.85 | 59.22 | 99.42 |
| 2. ONNX Runtime | efficientsam-ti | fp32 | cuda_ep | 1.97 | 182.9 | 11.19 | 0.71 | – | 197.1 | 1,662 | 2,912 | 95 | 19.3 | 79.80 | 44.46 | 99.97 |
| 2. ONNX Runtime | efficientsam-ti | fp16 | trt_ep | 1.92 | 27.2 | 4.32 | 0.68 | – | 34.2 | 2,245 | 4,263 | 90 | 16.7 | 79.94 | 45.16 | 99.05 |
| 2. ONNX Runtime | efficientsam-ti | fp16 | trt_ep_lnfp32 | 1.91 | 27.1 | 4.31 | 0.67 | – | 34.1 | 2,316 | 4,218 | 89 | 16.6 | 79.93 | 45.16 | 98.99 |
| 2. ONNX Runtime | efficientsam-s | fp32 | cuda_ep | 1.99 | 379.1 | 11.18 | 0.73 | – | 393.5 | 2,370 | 4,039 | 96 | 20.0 | 81.81 | 54.51 | 99.86 |
| 2. ONNX Runtime | efficientsam-s | fp16 | trt_ep | 1.92 | 60.4 | 4.28 | 0.68 | – | 67.4 | 2,698 | 4,322 | 94 | 17.9 | 81.85 | 54.21 | 99.37 |
| 2. ONNX Runtime | efficientsam-s | fp16 | trt_ep_lnfp32 | 1.94 | 60.1 | 4.32 | 0.70 | – | 67.5 | 2,581 | 4,384 | 92 | 17.8 | 81.80 | 54.21 | 99.41 |
| 3. TensorRT | sam2.1-tiny | enc fp16 / dec fp32 | torch pre/post | 1.95 | 67.9 | 7.96 | 0.24 | – | 78.3 | 658 | 2,456 | 91 | 18.5 | 82.19 | 51.97 | 99.82 |
| 3. TensorRT | sam2.1-tiny | enc fp16 / dec fp16 | torch pre/post | 1.96 | 67.8 | 4.90 | 0.26 | – | 75.2 | 316 | 2,104 | 89 | 18.8 | 82.18 | 51.97 | 99.75 |
| 3. TensorRT | sam2.1-tiny | enc int8 / dec fp16 | torch pre/post | 1.96 | 67.4 | 4.89 | 0.25 | – | 75.0 | 351 | 2,126 | 87 | 18.6 | 82.23 | 51.97 | 99.73 |
| 3. TensorRT | sam2.1-tiny | enc int8qdq / dec fp16 | torch pre/post | 2.00 | 70.4 | 5.11 | 0.30 | – | 78.8 | 260 | 2,247 | 83 | 18.6 | 82.15 | 52.33 | 90.60 |
| 3. TensorRT | sam2.1-small | enc int8qdq / dec fp16 | torch pre/post | 1.96 | 80.5 | 4.94 | 0.25 | – | 87.9 | 499 | 2,265 | 91 | 18.3 | 81.30 | 51.12 | 89.08 |
| 3. TensorRT | sam2.1-small | enc fp16 / dec fp32 | torch pre/post | 1.97 | 77.6 | 7.98 | 0.26 | – | 88.1 | 693 | 2,512 | 92 | 18.8 | 81.79 | 58.85 | 99.76 |
| 3. TensorRT | sam2.1-small | enc fp16 / dec fp16 | torch pre/post | 1.97 | 77.5 | 4.96 | 0.26 | – | 84.9 | 357 | 2,198 | 90 | 19.0 | 81.91 | 59.22 | 99.50 |
| 3. TensorRT | sam2.1-small | enc int8 / dec fp16 | torch pre/post | 1.98 | 76.6 | 4.95 | 0.26 | – | 84.3 | 318 | 2,304 | 89 | 19.0 | 81.82 | 58.84 | 99.65 |
| 3. TensorRT | efficientsam-ti | enc fp16 / dec fp32 | torch pre/post | 1.93 | 27.1 | 7.18 | 0.68 | – | 37.0 | 272 | 2,067 | 92 | 16.9 | 79.81 | 44.77 | 99.53 |
| 3. TensorRT | efficientsam-ti | enc fp16 / dec fp16 | torch pre/post | 1.93 | 27.0 | 4.23 | 0.69 | – | 34.0 | 296 | 1,841 | 89 | 16.8 | 79.93 | 45.16 | 99.04 |
| 3. TensorRT | efficientsam-ti | enc int8 / dec fp16 | torch pre/post | 1.92 | 26.9 | 4.19 | 0.70 | – | 33.8 | 288 | 1,840 | 89 | 16.7 | 80.22 | 45.12 | 97.92 |
| 3. TensorRT | efficientsam-ti | enc int8qdq / dec fp16 | torch pre/post | 1.91 | 28.1 | 4.22 | 0.68 | – | 35.0 | 297 | 1,861 | 89 | 17.0 | 79.83 | 44.86 | 95.28 |
| 3. TensorRT | efficientsam-s | enc fp16 / dec fp32 | torch pre/post | 1.91 | 59.8 | 7.14 | 0.69 | – | 69.7 | 409 | 2,105 | 94 | 17.8 | 81.76 | 54.21 | 99.38 |
| 3. TensorRT | efficientsam-s | enc fp16 / dec fp16 | torch pre/post | 1.91 | 59.8 | 4.20 | 0.68 | – | 66.9 | 332 | 1,877 | 93 | 17.9 | 81.85 | 54.21 | 99.37 |
| 3. TensorRT | efficientsam-s | enc int8 / dec fp16 | torch pre/post | 1.92 | 60.1 | 4.22 | 0.69 | – | 67.0 | 293 | 1,883 | 93 | 17.8 | 81.74 | 55.53 | 98.78 |
| 3. TensorRT | efficientsam-s | enc int8qdq / dec fp16 | torch pre/post | 1.93 | 57.3 | 4.21 | 0.69 | – | 64.2 | 288 | 1,902 | 93 | 17.9 | 81.76 | 54.12 | 97.26 |
| 4. TensorRT + CUDA kernels | sam2.1-tiny | enc fp16 / dec fp16 | gpu pre/post | 0.48 | 67.7 | 4.53 | 0.19 | 0.61 | 73.2 | 339 | 1,686 | 90 | 18.5 | 82.18 | 51.97 | 99.75 |
| 4. TensorRT + CUDA kernels | sam2.1-tiny | enc int8 / dec fp16 | gpu pre/post | 0.49 | 68.0 | 4.56 | 0.19 | 0.61 | 74.0 | 412 | 1,704 | 88 | 18.6 | 82.19 | 51.97 | 99.66 |
| 4. TensorRT + CUDA kernels | sam2.1-tiny | enc int8qdq / dec fp16 | gpu pre/post | 0.48 | 68.4 | 4.53 | 0.18 | 0.60 | 73.8 | 483 | 1,703 | 89 | 17.9 | 82.11 | 51.71 | 90.88 |
| 4. TensorRT + CUDA kernels | sam2.1-small | enc int8qdq / dec fp16 | gpu pre/post | 0.48 | 80.3 | 4.54 | 0.18 | 0.60 | 85.7 | 266 | 1,789 | 92 | 18.3 | 81.28 | 51.92 | 89.33 |
| 4. TensorRT + CUDA kernels | sam2.1-small | enc fp16 / dec fp16 | gpu pre/post | 0.48 | 78.1 | 4.59 | 0.19 | 0.63 | 83.6 | 417 | 1,865 | 92 | 19.1 | 81.90 | 59.22 | 99.49 |
| 4. TensorRT + CUDA kernels | sam2.1-small | enc int8 / dec fp16 | gpu pre/post | 0.48 | 77.2 | 4.57 | 0.19 | 0.63 | 82.7 | 314 | 1,888 | 92 | 18.9 | 81.91 | 59.20 | 99.42 |
| 4. TensorRT + CUDA kernels | efficientsam-ti | enc fp16 / dec fp16 | gpu pre/post | 0.47 | 26.9 | 4.02 | 0.22 | 0.57 | 31.7 | 240 | 1,453 | 91 | 16.1 | 79.93 | 45.16 | 99.03 |
| 4. TensorRT + CUDA kernels | efficientsam-ti | enc int8 / dec fp16 | gpu pre/post | 0.47 | 26.7 | 4.01 | 0.22 | 0.59 | 31.5 | 216 | 1,458 | 92 | 16.1 | 79.86 | 45.16 | 98.23 |
| 4. TensorRT + CUDA kernels | efficientsam-ti | enc int8qdq / dec fp16 | gpu pre/post | 0.47 | 28.0 | 4.03 | 0.22 | 0.59 | 32.8 | 248 | 1,452 | 91 | 15.9 | 79.67 | 45.60 | 95.26 |
| 4. TensorRT + CUDA kernels | efficientsam-s | enc fp16 / dec fp16 | gpu pre/post | 0.47 | 59.8 | 4.02 | 0.21 | 0.59 | 65.1 | 252 | 1,467 | 94 | 17.4 | 81.85 | 54.30 | 99.49 |
| 4. TensorRT + CUDA kernels | efficientsam-s | enc int8 / dec fp16 | gpu pre/post | 0.47 | 59.9 | 4.01 | 0.22 | 0.60 | 64.7 | 223 | 1,469 | 94 | 17.5 | 81.74 | 55.53 | 98.77 |
| 4. TensorRT + CUDA kernels | efficientsam-s | enc int8qdq / dec fp16 | gpu pre/post | 0.47 | 57.1 | 4.01 | 0.22 | 0.59 | 61.9 | 228 | 1,487 | 94 | 17.4 | 81.81 | 54.65 | 97.66 |

## Speed-up ladder (against PyTorch FP32, same model)

Per step, the configuration with the lowest end-to-end latency among those whose masks agree with the FP32 masks at >= 99 % mIoU.

| Model | Step | Precision / variant | Encoder ms | × | Decoder ms | × | End-to-end ms | × | mIoU vs FP32 |
|---|---|---|---|---|---|---|---|---|---|
| sam2.1-tiny | 1. PyTorch (baseline) | fp32 / eager | 343.2 | 1.00× | 17.79 | 1.00× | 364.2 | 1.00× | (reference) |
| sam2.1-tiny | 1. PyTorch | fp16 / eager | 129.9 | 2.64× | 21.33 | 0.83× | 153.9 | 2.37× | 99.95 |
| sam2.1-tiny | 2. ONNX Runtime | fp16 / trt_ep | 65.3 | 5.26× | 5.03 | 3.53× | 72.8 | 5.00× | 99.76 |
| sam2.1-tiny | 3. TensorRT | enc int8 / dec fp16 / torch pre/post | 67.4 | 5.09× | 4.89 | 3.64× | 75.0 | 4.86× | 99.73 |
| sam2.1-tiny | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 / gpu pre/post | 67.7 | 5.07× | 4.53 | 3.93× | 73.2 | 4.98× | 99.75 |
| sam2.1-small | 1. PyTorch (baseline) | fp32 / eager | 410.4 | 1.00× | 17.71 | 1.00× | 430.9 | 1.00× | (reference) |
| sam2.1-small | 1. PyTorch | fp16 / eager | 146.6 | 2.80× | 21.48 | 0.82× | 170.7 | 2.52× | 99.92 |
| sam2.1-small | 2. ONNX Runtime | fp16 / trt_ep_lnfp32 | 75.5 | 5.44× | 5.09 | 3.48× | 83.2 | 5.18× | 99.42 |
| sam2.1-small | 3. TensorRT | enc int8 / dec fp16 / torch pre/post | 76.6 | 5.36× | 4.95 | 3.57× | 84.3 | 5.11× | 99.65 |
| sam2.1-small | 4. TensorRT + CUDA kernels | enc int8 / dec fp16 / gpu pre/post | 77.2 | 5.32× | 4.57 | 3.88× | 82.7 | 5.21× | 99.42 |
| efficientsam-ti | 1. PyTorch (baseline) | fp32 / eager | 410.3 | 1.00× | 16.46 | 1.00× | 430.1 | 1.00× | (reference) |
| efficientsam-ti | 1. PyTorch | fp16 / eager | 251.5 | 1.63× | 19.62 | 0.84× | 274.4 | 1.57× | 99.89 |
| efficientsam-ti | 2. ONNX Runtime | fp16 / trt_ep | 27.2 | 15.11× | 4.32 | 3.81× | 34.2 | 12.59× | 99.05 |
| efficientsam-ti | 3. TensorRT | enc fp16 / dec fp16 / torch pre/post | 27.0 | 15.17× | 4.23 | 3.89× | 34.0 | 12.64× | 99.04 |
| efficientsam-ti | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 / gpu pre/post | 26.9 | 15.25× | 4.02 | 4.09× | 31.7 | 13.57× | 99.03 |
| efficientsam-s | 1. PyTorch (baseline) | fp32 / eager | 883.3 | 1.00× | 16.53 | 1.00× | 903.2 | 1.00× | (reference) |
| efficientsam-s | 1. PyTorch | fp16 / eager | 506.3 | 1.74× | 19.18 | 0.86× | 528.8 | 1.71× | 99.95 |
| efficientsam-s | 2. ONNX Runtime | fp16 / trt_ep | 60.4 | 14.63× | 4.28 | 3.87× | 67.4 | 13.40× | 99.37 |
| efficientsam-s | 3. TensorRT | enc fp16 / dec fp16 / torch pre/post | 59.8 | 14.77× | 4.20 | 3.93× | 66.9 | 13.50× | 99.37 |
| efficientsam-s | 4. TensorRT + CUDA kernels | enc fp16 / dec fp16 / gpu pre/post | 59.8 | 14.76× | 4.02 | 4.11× | 65.1 | 13.87× | 99.49 |

## Interactive clicking (steps 5 and 6)

Per click: prompt upload + decoder + mask upscale + connected components, with the image embedding cached ("cached") or recomputed on every click ("re-encode"). 149 objects x 3 simulated clicks per run. mIoU against COCO GT after 1, 2 and 3 clicks.

| Model | Variant | Precision | Click ms (median) | Click 1 | Clicks 2-3 | p90 | Encoder ms (once per image) | mIoU @1 | @2 | @3 | Peak RAM | GPU % | Power W |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sam2.1-tiny | cached | enc fp16 / dec fp16 | 5.73 | 5.51 | 5.81 | 6.92 | 69.6 | 51.97 | 76.03 | 82.88 | 532 | 71 | 16.5 |
| sam2.1-tiny | re-encode | enc fp16 / dec fp16 | 73.90 | 73.73 | 73.99 | 75.19 | 69.2 | 51.97 | 76.03 | 82.88 | 532 | 94 | 20.0 |
| sam2.1-tiny | cached + CUDA graph | enc fp16 / dec fp16 | 4.46 | 4.34 | 4.49 | 5.76 | 68.4 | 51.97 | 76.03 | 82.88 | 257 | 73 | 16.5 |
| sam2.1-small | cached | enc fp16 / dec fp16 | 5.73 | 5.52 | 5.79 | 6.92 | 78.4 | 59.22 | 77.06 | 83.77 | 340 | 70 | 16.4 |
| sam2.1-small | re-encode | enc fp16 / dec fp16 | 83.91 | 83.81 | 83.94 | 85.33 | 78.8 | 59.22 | 77.06 | 83.77 | 340 | 94 | 20.3 |
| sam2.1-small | cached + CUDA graph | enc fp16 / dec fp16 | 4.47 | 4.38 | 4.51 | 5.70 | 78.8 | 59.22 | 77.06 | 83.77 | 449 | 76 | 17.1 |
| efficientsam-ti | cached | enc fp16 / dec fp16 | 4.98 | 4.84 | 5.03 | 6.32 | 27.8 | 45.16 | 68.64 | 73.44 | 246 | 65 | 14.0 |
| efficientsam-ti | re-encode | enc fp16 / dec fp16 | 32.33 | 32.19 | 32.39 | 33.71 | 27.8 | 45.16 | 68.64 | 73.44 | 246 | 89 | 17.8 |
| efficientsam-ti | cached + CUDA graph | enc fp16 / dec fp16 | 4.49 | 4.35 | 4.56 | 5.88 | 27.8 | 45.16 | 68.64 | 73.44 | 228 | 64 | 14.3 |
| efficientsam-s | cached | enc fp16 / dec fp16 | 4.96 | 4.90 | 5.01 | 6.94 | 60.6 | 54.30 | 70.53 | 75.27 | 194 | 72 | 15.3 |
| efficientsam-s | re-encode | enc fp16 / dec fp16 | 65.54 | 65.46 | 65.61 | 67.30 | 60.6 | 54.30 | 70.53 | 75.27 | 194 | 93 | 18.9 |
| efficientsam-s | cached + CUDA graph | enc fp16 / dec fp16 | 4.51 | 4.45 | 4.55 | 6.47 | 60.8 | 54.30 | 70.53 | 75.27 | 225 | 74 | 15.4 |

## Batched prompts (step 6)

One decoder call for B one-click prompts on the same cached embedding, plus the upscale of all B masks. IoU vs B=1 = every batched mask against the same prompt decoded alone.

| Model | B | CUDA graph | ms per call | ms per prompt | prompts/s | mIoU vs B=1 | min IoU vs B=1 |
|---|---|---|---|---|---|---|---|
| sam2.1-tiny | 1 | no | 4.26 | 4.262 | 235 | – | – |
| sam2.1-tiny | 2 | no | 8.15 | 4.074 | 245 | 99.99 | 99.54 |
| sam2.1-tiny | 4 | no | 14.46 | 3.616 | 277 | 99.99 | 99.54 |
| sam2.1-tiny | 8 | no | 27.72 | 3.465 | 289 | 99.99 | 99.54 |
| sam2.1-tiny | 16 | no | 53.95 | 3.372 | 297 | 99.99 | 99.54 |
| sam2.1-tiny | 1 | yes | 3.72 | 3.724 | 269 | 100.00 | 100.00 |
| sam2.1-tiny | 2 | yes | 7.59 | 3.796 | 263 | 99.99 | 99.54 |
| sam2.1-tiny | 4 | yes | 13.93 | 3.483 | 287 | 99.99 | 99.54 |
| sam2.1-tiny | 8 | yes | 27.39 | 3.424 | 292 | 99.99 | 99.54 |
| sam2.1-tiny | 16 | yes | 53.67 | 3.354 | 298 | 99.99 | 99.54 |
| sam2.1-small | 1 | no | 4.29 | 4.290 | 233 | – | – |
| sam2.1-small | 2 | no | 8.17 | 4.087 | 245 | 99.99 | 99.84 |
| sam2.1-small | 4 | no | 14.55 | 3.636 | 275 | 99.99 | 99.84 |
| sam2.1-small | 8 | no | 28.20 | 3.525 | 284 | 99.99 | 99.84 |
| sam2.1-small | 16 | no | 54.78 | 3.424 | 292 | 99.99 | 99.84 |
| sam2.1-small | 1 | yes | 3.79 | 3.792 | 264 | 100.00 | 100.00 |
| sam2.1-small | 2 | yes | 7.65 | 3.827 | 261 | 99.99 | 99.84 |
| sam2.1-small | 4 | yes | 14.08 | 3.519 | 284 | 99.99 | 99.84 |
| sam2.1-small | 8 | yes | 27.70 | 3.462 | 289 | 99.99 | 99.84 |
| sam2.1-small | 16 | yes | 53.67 | 3.355 | 298 | 99.99 | 99.84 |
| efficientsam-ti | 1 | no | 4.22 | 4.220 | 237 | – | – |
| efficientsam-ti | 2 | no | 7.71 | 3.853 | 260 | 99.94 | 99.46 |
| efficientsam-ti | 4 | no | 13.12 | 3.279 | 305 | 99.93 | 99.17 |
| efficientsam-ti | 8 | no | 23.97 | 2.996 | 334 | 99.93 | 99.17 |
| efficientsam-ti | 16 | no | 46.65 | 2.915 | 343 | 99.93 | 99.17 |
| efficientsam-ti | 1 | yes | 3.74 | 3.744 | 267 | 100.00 | 100.00 |
| efficientsam-ti | 2 | yes | 7.25 | 3.623 | 276 | 99.94 | 99.46 |
| efficientsam-ti | 4 | yes | 12.61 | 3.152 | 317 | 99.93 | 99.17 |
| efficientsam-ti | 8 | yes | 23.55 | 2.944 | 340 | 99.93 | 99.17 |
| efficientsam-ti | 16 | yes | 45.65 | 2.853 | 351 | 99.93 | 99.17 |
| efficientsam-s | 1 | no | 4.33 | 4.329 | 231 | – | – |
| efficientsam-s | 2 | no | 7.76 | 3.879 | 258 | 99.58 | 63.46 |
| efficientsam-s | 4 | no | 13.28 | 3.319 | 301 | 99.73 | 63.46 |
| efficientsam-s | 8 | no | 24.06 | 3.008 | 332 | 99.73 | 63.46 |
| efficientsam-s | 16 | no | 46.87 | 2.929 | 341 | 99.73 | 63.46 |
| efficientsam-s | 1 | yes | 3.88 | 3.877 | 258 | 100.00 | 100.00 |
| efficientsam-s | 2 | yes | 7.34 | 3.669 | 273 | 99.58 | 63.46 |
| efficientsam-s | 4 | yes | 12.67 | 3.168 | 316 | 99.73 | 63.46 |
| efficientsam-s | 8 | yes | 23.63 | 2.953 | 339 | 99.73 | 63.46 |
| efficientsam-s | 16 | yes | 45.87 | 2.867 | 349 | 99.73 | 63.46 |

## TensorRT engine builds

Build time as reported by trtexec (or measured around the build call for the INT8 engines, which includes calibration). Times do not include waiting for the shared GPU lock.

| Model | Engine | Build s | Size MB | Note |
|---|---|---|---|---|
| sam2.1-tiny | decoder_fp16 | 80 | 12 |  |
| sam2.1-tiny | decoder_fp32 | 27 | 22 |  |
| sam2.1-tiny | encoder_fp16 | 186 | 55 |  |
| sam2.1-tiny | encoder_int8 | 457 | 57 | TensorRT entropy calibration, 32 images, build includes calibration |
| sam2.1-tiny | encoder_int8qdq | 250 | 34 | ModelOpt INT8 Q/DQ (Linear + Conv), max calibration, 32 images |
| sam2.1-small | decoder_fp16 | 78 | 12 |  |
| sam2.1-small | decoder_fp32 | 28 | 22 |  |
| sam2.1-small | encoder_fp16 | 189 | 69 |  |
| sam2.1-small | encoder_int8 | 520 | 72 | TensorRT entropy calibration, 32 images, build includes calibration |
| sam2.1-small | encoder_int8qdq | 230 | 43 | ModelOpt INT8 Q/DQ (Linear + Conv), max calibration, 32 images |
| efficientsam-ti | decoder_fp16 | 123 | 13 |  |
| efficientsam-ti | decoder_fp32 | 23 | 21 |  |
| efficientsam-ti | encoder_fp16 | 69 | 18 |  |
| efficientsam-ti | encoder_int8 | 362 | 18 | TensorRT entropy calibration, 32 images, build includes calibration |
| efficientsam-ti | encoder_int8qdq | 96 | 12 | ModelOpt INT8 Q/DQ (Linear + Conv), max calibration, 32 images |
| efficientsam-s | decoder_fp16 | 100 | 13 |  |
| efficientsam-s | decoder_fp32 | 23 | 21 |  |
| efficientsam-s | encoder_fp16 | 75 | 49 |  |
| efficientsam-s | encoder_int8 | 550 | 50 | TensorRT entropy calibration, 32 images, build includes calibration |
| efficientsam-s | encoder_int8qdq | 105 | 28 | ModelOpt INT8 Q/DQ (Linear + Conv), max calibration, 32 images |

## Parity of the exported modules with the official predictors (FP32, first 10 images)

| Model | Box prompts: mean IoU | min IoU | Point prompts: mean IoU | min IoU |
|---|---|---|---|---|
| sam2.1-tiny | 0.999999 | 0.999974 | 0.999995 | 0.999952 |
| sam2.1-small | 0.999986 | 0.999585 | 0.999999 | 0.999977 |
| efficientsam-ti | 0.999999 | 0.999983 | 1.000000 | 1.000000 |
| efficientsam-s | 1.000000 | 1.000000 | 0.999999 | 0.999959 |
