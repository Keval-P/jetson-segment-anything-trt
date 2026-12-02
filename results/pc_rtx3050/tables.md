# PC results: RTX 3050 6 GB (sm_86)

Same scripts, data (50 COCO images, 149 objects, 298 prompts) and protocol as the Jetson tables in `../tables.md`; median of 3 runs. Latency in ms. GPU memory = device memory of the benchmark process (nvidia-smi, peak; includes the CUDA context). mIoU in %.

## Main table

| Step | Model | Precision | Variant | Pre | Encoder | Decoder | Post | End-to-end | GPU mem MB | Process RSS MB | mIoU GT box | mIoU GT point | vs FP32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1. PyTorch | efficientsam-ti | fp32 | eager | 0.85 | 165.6 | 6.57 | 0.66 | 174.1 | 612 | 1,386 | 79.80 | 44.46 | (reference) |
| 1. PyTorch | efficientsam-ti | fp16 | eager | 0.84 | 106.5 | 5.32 | 0.65 | 113.8 | 604 | 1,626 | 79.75 | 44.45 | 99.89 |
| 2. ONNX Runtime | efficientsam-ti | fp32 | cuda_ep | 0.85 | 101.0 | 6.16 | 0.68 | 109.0 | 1,396 | 1,335 | 79.80 | 44.46 | 99.97 |
| 2. ONNX Runtime | efficientsam-ti | fp16 | trt_ep | 0.83 | 13.4 | 1.94 | 0.65 | 17.0 | 878 | 4,176 | 79.94 | 45.15 | 99.04 |
| 3. TensorRT | efficientsam-ti | enc fp16 / dec fp16 | torch pre/post | 0.84 | 13.5 | 1.90 | 0.63 | 17.0 | 594 | 1,238 | 79.94 | 45.15 | 99.04 |
| 4. TensorRT + CUDA kernels | efficientsam-ti | enc fp16 / dec fp16 | gpu pre/post | 0.37 | 13.4 | 1.78 | 0.06 | 15.8 | 562 | 906 | 79.93 | 45.16 | 99.04 |
| 7. Pure CUDA | efficientsam-ti | fp16 / fp32 acc | own GEMM, CUDA graphs | 0.24 | 20.7 | 1.58 | 0.04 | 23.0 | 222 | 254 | 79.80 | 44.45 | 99.96 |
| 7. Pure CUDA | efficientsam-ti | fp16 / fp32 acc | own GEMM, no graphs | 0.24 | 20.3 | 1.61 | 0.03 | 22.5 | 222 | 254 | 79.80 | 44.45 | 99.96 |
| 7. Pure CUDA | efficientsam-ti | fp16 / fp32 acc | cuBLAS GEMM, CUDA graphs | 0.24 | 24.1 | 1.95 | 0.04 | 26.6 | 312 | 516 | 79.80 | 44.45 | 99.97 |
| 7. Pure CUDA | efficientsam-ti | fp16 / fp32 acc | own GEMM, CUDA graphs, FP16-acc attention | 0.24 | 16.3 | 1.61 | 0.04 | 18.3 | 222 | 254 | 79.80 | 44.45 | 99.95 |
| 1. PyTorch | efficientsam-s | fp32 | eager | 0.83 | 345.7 | 6.62 | 0.66 | 354.3 | 1,064 | 1,365 | 81.81 | 54.61 | (reference) |
| 1. PyTorch | efficientsam-s | fp16 | eager | 0.83 | 216.4 | 5.15 | 0.66 | 223.5 | 1,054 | 1,614 | 81.85 | 54.60 | 99.93 |
| 2. ONNX Runtime | efficientsam-s | fp32 | cuda_ep | 0.84 | 209.7 | 6.17 | 0.66 | 217.5 | 2,546 | 1,392 | 81.81 | 54.51 | 99.86 |
| 2. ONNX Runtime | efficientsam-s | fp16 | trt_ep | 0.84 | 27.9 | 1.96 | 0.65 | 31.8 | 988 | 4,446 | 81.80 | 54.31 | 99.53 |
| 3. TensorRT | efficientsam-s | enc fp16 / dec fp16 | torch pre/post | 0.84 | 28.1 | 1.95 | 0.66 | 31.8 | 640 | 1,237 | 81.80 | 54.31 | 99.53 |
| 4. TensorRT + CUDA kernels | efficientsam-s | enc fp16 / dec fp16 | gpu pre/post | 0.38 | 28.0 | 1.83 | 0.07 | 30.4 | 608 | 890 | 81.80 | 54.20 | 99.42 |
| 7. Pure CUDA | efficientsam-s | fp16 / fp32 acc | own GEMM, CUDA graphs | 0.24 | 47.3 | 1.62 | 0.04 | 49.4 | 274 | 288 | 81.77 | 54.51 | 99.77 |
| 7. Pure CUDA | efficientsam-s | fp16 / fp32 acc | own GEMM, no graphs | 0.24 | 46.9 | 1.67 | 0.04 | 49.0 | 274 | 288 | 81.77 | 54.51 | 99.77 |
| 7. Pure CUDA | efficientsam-s | fp16 / fp32 acc | cuBLAS GEMM, CUDA graphs | 0.24 | 51.9 | 1.98 | 0.04 | 54.4 | 412 | 524 | 81.77 | 54.51 | 99.77 |
| 7. Pure CUDA | efficientsam-s | fp16 / fp32 acc | own GEMM, CUDA graphs, FP16-acc attention | 0.24 | 39.6 | 1.69 | 0.04 | 41.8 | 274 | 288 | 81.77 | 54.61 | 99.89 |

## Interactive clicks (encoder once per image, 3 clicks per object)

A click = prompt upload + decoder + mask upscale + connected components.

| Step | Model | Variant | ms per click | p90 | Encoder ms | mIoU click 1 | 2 | 3 |
|---|---|---|---|---|---|---|---|---|
| 6. TensorRT + CUDA graph | efficientsam-ti | cached + CUDA graph | 1.91 | 2.62 | 13.6 | 45.16 | 68.63 | 73.42 |
| 7. Pure CUDA | efficientsam-ti | cached + CUDA graph | 1.84 | 2.52 | 20.0 | 44.45 | 68.53 | 73.50 |
| 7. Pure CUDA | efficientsam-ti | cached + CUDA graph, FP16-acc attention | 1.86 | 2.54 | 16.2 | 44.45 | 68.53 | 73.50 |
| 6. TensorRT + CUDA graph | efficientsam-s | cached + CUDA graph | 1.97 | 2.77 | 28.0 | 54.20 | 70.53 | 75.28 |
| 7. Pure CUDA | efficientsam-s | cached + CUDA graph | 1.97 | 2.74 | 45.4 | 54.51 | 70.45 | 75.10 |
| 7. Pure CUDA | efficientsam-s | cached + CUDA graph, FP16-acc attention | 2.01 | 2.83 | 38.1 | 54.61 | 70.45 | 75.11 |

## Pure CUDA engine, efficientsam-ti: stand-alone C++ benchmark (`sam_bench`)

No Python in the process; one 640 x 480 synthetic image and a box prompt, a stream sync after each phase. End-to-end here is the chain without the syncs in between.

| GEMM | Pre | Encoder | Decoder | Post | End-to-end | One more click | Device memory MB |
|---|---|---|---|---|---|---|---|
| own (mma.sync) | 0.25 | 20.77 | 1.59 | 0.044 | 22.94 | 1.59 | 144 |
| own, FP16-accumulate flash attention | 0.24 | 16.87 | 1.64 | 0.043 | 18.82 | 1.78 | 144 |
| cuBLAS + epilogue kernel | 0.24 | 24.32 | 2.02 | 0.043 | 26.42 | 2.06 | 202 |

Self-test against reference kernels: GEMM max rel. error 1.1e-06, flash attention 4.1e-04.

GEMM ablation, every GEMM shape of the network (µs per call, median of 50, FP16 output). cuBLAS + epilogue = cublasGemmEx (FP32 compute) into FP32 + the engine's epilogue as a separate kernel, which is what the engine runs in the cuBLAS build; cuBLAS FP16 = cuBLAS writing FP16 itself, the GEMM alone:

| M | N | K | own | cuBLAS + epilogue | cuBLAS FP16 | own / cuBLAS FP16 |
|---|---|---|---|---|---|---|
| 4096 | 576 | 192 | 109.6 | 205.8 | 96.3 | 1.14 |
| 4096 | 192 | 192 | 43.0 | 87.0 | 48.0 | 0.90 |
| 4096 | 768 | 192 | 142.3 | 268.3 | 117.8 | 1.21 |
| 4096 | 192 | 768 | 138.2 | 194.3 | 153.6 | 0.90 |
| 4096 | 256 | 2304 | 514.0 | 488.4 | 396.3 | 1.30 |
| 4096 | 256 | 256 | 62.5 | 109.6 | 55.3 | 1.13 |
| 16384 | 128 | 64 | 46.9 | 171.0 | 60.1 | 0.78 |

Where the time goes (eager run with an event between ops, ms; graphs remove most of the launch gaps):

| Op | ms | with FP16-accumulate flash attention |
|---|---|---|
| enc.patch_embed_gemm | 0.143 | 0.147 |
| enc.layernorm | 0.861 | 0.853 |
| enc.qkv_gemm | 1.219 | 1.292 |
| enc.flash_attention | 13.766 | 9.140 |
| enc.proj_gemm_residual | 0.875 | 0.779 |
| enc.fc1_gemm_gelu | 1.894 | 1.728 |
| enc.fc2_gemm_residual | 1.570 | 1.798 |
| enc.neck | 0.789 | 0.823 |
| enc.decoder_layer0_projections | 0.179 | 0.189 |
| dec.prompt_encoder | 0.008 | 0.006 |
| dec.token_side | 0.432 | 0.469 |
| dec.image_side_gemms | 0.248 | 0.263 |
| dec.attn_tokens_to_image | 0.112 | 0.128 |
| dec.attn_image_to_tokens | 0.126 | 0.139 |
| dec.layernorm_keys | 0.227 | 0.226 |
| dec.final_attention | 0.152 | 0.170 |
| dec.upscale_convT1 | 0.064 | 0.072 |
| dec.groupnorm_gelu | 0.079 | 0.079 |
| dec.upscale_convT2 | 0.072 | 0.073 |
| dec.iou_and_hyper_heads | 0.029 | 0.031 |
| dec.mask_product | 0.062 | 0.062 |

## Pure CUDA engine, efficientsam-s: stand-alone C++ benchmark (`sam_bench`)

No Python in the process; one 640 x 480 synthetic image and a box prompt, a stream sync after each phase. End-to-end here is the chain without the syncs in between.

| GEMM | Pre | Encoder | Decoder | Post | End-to-end | One more click | Device memory MB |
|---|---|---|---|---|---|---|---|
| own (mma.sync) | 0.26 | 47.48 | 1.62 | 0.045 | 49.44 | 1.75 | 196 |
| own, FP16-accumulate flash attention | 0.37 | 40.16 | 1.73 | 0.046 | 42.35 | 1.83 | 196 |
| cuBLAS + epilogue kernel | 0.26 | 51.91 | 2.01 | 0.042 | 54.33 | 2.07 | 302 |

Self-test against reference kernels: GEMM max rel. error 1.1e-06, flash attention 4.1e-04.

GEMM ablation, every GEMM shape of the network (µs per call, median of 50, FP16 output). cuBLAS + epilogue = cublasGemmEx (FP32 compute) into FP32 + the engine's epilogue as a separate kernel, which is what the engine runs in the cuBLAS build; cuBLAS FP16 = cuBLAS writing FP16 itself, the GEMM alone:

| M | N | K | own | cuBLAS + epilogue | cuBLAS FP16 | own / cuBLAS FP16 |
|---|---|---|---|---|---|---|
| 4096 | 1152 | 384 | 346.2 | 528.4 | 278.4 | 1.24 |
| 4096 | 384 | 384 | 122.9 | 176.0 | 98.3 | 1.25 |
| 4096 | 1536 | 384 | 472.2 | 707.3 | 415.5 | 1.14 |
| 4096 | 384 | 1536 | 430.4 | 471.0 | 385.0 | 1.12 |
| 4096 | 256 | 2304 | 455.7 | 449.4 | 383.6 | 1.19 |
| 4096 | 256 | 256 | 61.2 | 107.6 | 54.1 | 1.13 |
| 16384 | 128 | 64 | 46.1 | 170.9 | 58.3 | 0.79 |

Where the time goes (eager run with an event between ops, ms; graphs remove most of the launch gaps):

| Op | ms | with FP16-accumulate flash attention |
|---|---|---|
| enc.patch_embed_gemm | 0.259 | 0.278 |
| enc.layernorm | 1.686 | 1.715 |
| enc.qkv_gemm | 4.359 | 5.319 |
| enc.flash_attention | 25.346 | 16.209 |
| enc.proj_gemm_residual | 1.796 | 2.019 |
| enc.fc1_gemm_gelu | 6.227 | 6.945 |
| enc.fc2_gemm_residual | 5.943 | 5.900 |
| enc.neck | 0.880 | 0.914 |
| enc.decoder_layer0_projections | 0.360 | 0.191 |
| dec.prompt_encoder | 0.006 | 0.009 |
| dec.token_side | 0.449 | 0.481 |
| dec.image_side_gemms | 0.253 | 0.276 |
| dec.attn_tokens_to_image | 0.119 | 0.130 |
| dec.attn_image_to_tokens | 0.131 | 0.145 |
| dec.layernorm_keys | 0.228 | 0.245 |
| dec.final_attention | 0.162 | 0.369 |
| dec.upscale_convT1 | 0.065 | 0.086 |
| dec.groupnorm_gelu | 0.079 | 0.100 |
| dec.upscale_convT2 | 0.072 | 0.085 |
| dec.iou_and_hyper_heads | 0.030 | 0.044 |
| dec.mask_product | 0.062 | 0.064 |

## Pure CUDA per-layer parity against PyTorch FP32, efficientsam-ti (10 images, 64 prompts)

Cosine similarity and max |diff| / max |ref| of each tensor (mean over images, and the worst image). The decoder rows are given the PyTorch image embedding, so they measure the decoder alone.

| Tensor | cosine | worst | rel. max error | worst |
|---|---|---|---|---|
| patch+pos | 1.000000 | 1.000000 | 0.0001 | 0.0001 |
| block0 | 1.000000 | 1.000000 | 0.0004 | 0.0008 |
| block1 | 1.000000 | 1.000000 | 0.0007 | 0.0011 |
| block2 | 1.000000 | 0.999999 | 0.0013 | 0.0023 |
| block3 | 1.000000 | 0.999999 | 0.0016 | 0.0031 |
| block4 | 1.000000 | 0.999999 | 0.0016 | 0.0027 |
| block5 | 0.999999 | 0.999999 | 0.0022 | 0.0033 |
| block6 | 0.999999 | 0.999999 | 0.0023 | 0.0037 |
| block7 | 0.999999 | 0.999999 | 0.0018 | 0.0026 |
| block8 | 0.999999 | 0.999999 | 0.0019 | 0.0028 |
| block9 | 0.999999 | 0.999999 | 0.0019 | 0.0037 |
| block10 | 0.999999 | 0.999999 | 0.0020 | 0.0037 |
| block11 | 1.000000 | 0.999999 | 0.0013 | 0.0027 |
| neck (image embedding) | 1.000000 | 1.000000 | 0.0011 | 0.0022 |
| decoder queries | 1.000000 | 0.999999 | 0.0006 | 0.0016 |
| decoder keys | 1.000000 | 1.000000 | 0.0008 | 0.0016 |
| decoder u1 | 1.000000 | 1.000000 | 0.0009 | 0.0015 |
| decoder iou | 1.000000 | 0.999999 | 0.0002 | 0.0012 |
| decoder logits | 1.000000 | 1.000000 | 0.0007 | 0.0011 |

256 x 256 mask IoU against PyTorch FP32: decoder alone 99.99 % (min 99.90), full chain 99.98 % (min 99.81).

## Pure CUDA per-layer parity against PyTorch FP32, efficientsam-s (10 images, 64 prompts)

Cosine similarity and max |diff| / max |ref| of each tensor (mean over images, and the worst image). The decoder rows are given the PyTorch image embedding, so they measure the decoder alone.

| Tensor | cosine | worst | rel. max error | worst |
|---|---|---|---|---|
| patch+pos | 1.000000 | 1.000000 | 0.0005 | 0.0009 |
| block0 | 1.000000 | 1.000000 | 0.0010 | 0.0018 |
| block1 | 1.000000 | 0.999999 | 0.0017 | 0.0026 |
| block2 | 0.999999 | 0.999998 | 0.0028 | 0.0049 |
| block3 | 0.999999 | 0.999998 | 0.0032 | 0.0061 |
| block4 | 0.999999 | 0.999997 | 0.0037 | 0.0092 |
| block5 | 0.999999 | 0.999997 | 0.0033 | 0.0071 |
| block6 | 0.999999 | 0.999998 | 0.0037 | 0.0074 |
| block7 | 0.999999 | 0.999998 | 0.0032 | 0.0060 |
| block8 | 0.999999 | 0.999998 | 0.0036 | 0.0072 |
| block9 | 0.999999 | 0.999999 | 0.0032 | 0.0063 |
| block10 | 0.999999 | 0.999999 | 0.0033 | 0.0071 |
| block11 | 1.000000 | 0.999999 | 0.0023 | 0.0051 |
| neck (image embedding) | 1.000000 | 1.000000 | 0.0020 | 0.0040 |
| decoder queries | 1.000000 | 0.999999 | 0.0006 | 0.0027 |
| decoder keys | 1.000000 | 1.000000 | 0.0006 | 0.0010 |
| decoder u1 | 1.000000 | 1.000000 | 0.0008 | 0.0012 |
| decoder iou | 1.000000 | 0.999999 | 0.0002 | 0.0017 |
| decoder logits | 0.999845 | 0.990053 | 0.0072 | 0.4160 |

256 x 256 mask IoU against PyTorch FP32: decoder alone 99.43 % (min 63.57), full chain 98.99 % (min 63.57).

## TensorRT engine builds on the PC

| Model | Engine | Build s | MB | TensorRT |
|---|---|---|---|---|
| efficientsam-ti | encoder_fp16 | 26.8 | 18.1 | 10.16.1.11 |
| efficientsam-ti | decoder_fp16 | 39.3 | 12.6 | 10.16.1.11 |
| efficientsam-s | encoder_fp16 | 30.2 | 52.0 | 10.16.1.11 |
| efficientsam-s | decoder_fp16 | 37.6 | 12.6 | 10.16.1.11 |
