# The pure CUDA engine

EfficientSAM (ViT-Ti and ViT-S) with hand-written CUDA kernels for the whole network: pre-processing, image
encoder, prompt encoder, mask decoder and mask post-processing. At inference there is no TensorRT, no cuDNN, no
PyTorch and no ONNX Runtime; the library links only the static CUDA runtime. cuBLAS appears only in a separate
ablation build. Results are in the top-level README and in `../results/pc_rtx3050/tables.md`.

```bash
python export_weights.py --ckpt ../models/efficient_sam_vitt.pt --out esam_ti.bin   # CPU, plain PyTorch
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release        # sm_86 (RTX 30xx) and sm_87 (Jetson Orin) by default
cmake --build build -j 3
build/sam_bench --weights esam_ti.bin --selftest --profile                        # C++ only, no Python
python ../s7_pure_cuda.py --model efficientsam-ti --weights esam_ti.bin            # the COCO benchmark (step 7)
python check_layers.py --model efficientsam-ti --weights esam_ti.bin              # per-layer parity vs PyTorch
```

`-DSAM_CUBLAS_ABLATION=ON` builds the variant that can route every GEMM through `cublasGemmEx` (FP16 inputs,
FP32 compute) followed by the same epilogue as a separate kernel (`--cublas 1` / `s7_pure_cuda.py --cublas`).

Environment switches read when the engine is created: `SAM_FA_F16ACC=1` accumulates the flash attention's
QKᵀ and each 64-key block of PV in FP16 (`s7_pure_cuda.py --fa-f16acc`; faster on GeForce cards, where FP32
accumulation runs at half rate, and no faster on Orin); `SAM_FA_WARPS=4` uses 64-query attention blocks instead of
128; `SAM_GEMM_TILE=1|2|3` forces one GEMM tile size (128×128 / 128×64 / 64×64) for tuning.

## Files

| File | What |
|---|---|
| `export_weights.py` | checkpoint → flat weight file (header, tensor table, 256-byte aligned tensors; GEMM weights FP16, the rest FP32) |
| `src/engine.cu` | weight loader, buffers, encoder / decoder / post sequences, CUDA graphs, the C API, self-test and GEMM benchmark |
| `src/gemm.cuh` | tensor-core GEMM with fused epilogues |
| `src/attention.cuh` | flash attention for the encoder, the decoder's small attentions |
| `src/kernels.cuh` | pre-processing, LayerNorm, im2col, prompt encoder, token-side linear layers, GroupNorm, mask product, mask upscale |
| `src/sam_engine.h` | the C API |
| `src/sam_bench.cpp` | stand-alone benchmark |
| `sam_cuda.py` | ctypes binding (numpy only) used by `../s7_pure_cuda.py` and `check_layers.py` |
| `check_layers.py` | per-layer parity against the official PyTorch modules |

The connected-component kernels used for the interactive benchmark are the ones of `../cuda/kernels.cu`,
included as they are.

## Weight file

A 256-byte header (`ESAM`, version, width, depth, heads, MLP width, tensor count), a table of 96-byte entries
(name, dtype, shape, offset) and the tensors. The engine reads the file once and copies it into one device
allocation. Rearrangements done at export so the kernels read the weights directly:

- patch-embedding conv `[D,3,16,16]` → `[D,768]` in the (channel, ky, kx) order the pre-processing kernel writes
  each patch in, so the patch embedding is one GEMM;
- the 14×14 position embedding of the checkpoint is resized to 64×64 once (the model does this bicubic resize on
  every forward);
- neck 3×3 conv → `[256, 9·256]` matching the im2col of the token-major map;
- the 64×64 dense positional encoding of the prompt encoder, precomputed;
- decoder: the key projection of token→image attention and the query projection of image→token attention read
  the same input (keys + PE), so they are one `[256,256]` matrix;
- transposed convs `[Ci,Co,2,2]` → `[4·Co, Ci]`: a GEMM whose epilogue scatters each row into the 2×2 output block.

## What runs

Residual streams are FP32 (encoder tokens, decoder tokens and keys); every GEMM reads FP16 and accumulates in
FP32. Image size and the chosen mask index live in device memory, so one captured graph serves every image.

**Pre-processing** (one kernel): uint8 RGB → bilinear resize to 1024×1024 (PyTorch `align_corners=False`
arithmetic), ImageNet normalisation, written straight into FP16 patch vectors `[4096, 768]`: the A matrix of the
patch-embedding GEMM, so no im2col.

**Encoder graph** (per image): patch-embedding GEMM with bias + position embedding in the epilogue → 12 ×
[LayerNorm → QKV GEMM whose epilogue writes q, k, v head-major → flash attention → projection GEMM with the
residual add in the epilogue → LayerNorm → fc1 GEMM with GELU in the epilogue → fc2 GEMM with the residual add]
→ neck (1×1 conv GEMM, LayerNorm2d, im2col + 3×3 conv GEMM, LayerNorm2d) → image embedding `[64·64, 256]`.
The decoder's first-layer projections of the image embedding (keys + PE → k of token→image and q of
image→token; embedding → v) do not depend on the prompt, so they also run here, once per image.

**Decoder graph** (per click): prompt copy from pinned host memory (a graph node) → prompt encoder (Fourier
features + label embeddings, 11 tokens) → 2 two-way layers [token self-attention, tokens→image attention,
token MLP, image→tokens attention, LayerNorms] → final tokens→image attention → ConvT 256→64 (GEMM + scatter),
GroupNorm(1) + GELU, ConvT 64→32 (GEMM + scatter + GELU) → IoU head → the best of masks 1–3 picked on the GPU →
only that mask's hypernetwork MLP → mask product → 256×256 logits.

**Post** (one kernel): bicubic upscale to the image size and threshold at 0, the same arithmetic as the
bit-exact upscale of `../cuda/kernels.cu`.

## Kernels

| Kernel | How |
|---|---|
| GEMM | `mma.sync.m16n8k16` FP16 × FP16 → FP32, `ldmatrix` fragment loads, 3-stage `cp.async` pipeline, 8 warps, 64×64 tiles, or 128×64 for long K (chosen by measurement on the RTX 3050; 128×128 also built), shared-memory rows padded to 80 bytes (conflict-free `ldmatrix`). Epilogues: bias, GELU, residual add, QKV head scatter, transposed-conv scatter, position embedding |
| Flash attention | FlashAttention-2 style: 8 warps × 16 query rows per block, K/V tiles of 64 keys double-buffered with `cp.async`, S = QKᵀ and O += PV on `mma.sync` with FP32 accumulators, online softmax in registers (base-2 exponent, scale folded in), P reused as the A fragment straight from the S accumulators, V read with `ldmatrix.trans`. The 4,096 × 4,096 score matrix is never stored. Optional FP16 accumulation (`SAM_FA_F16ACC`) |
| LayerNorm | one warp per row, FP32 in, FP16 (and FP32, and FP16 of x + PE for the decoder keys) out |
| Decoder attention | token→image (11 queries, 4,096 keys): one block per query and head, per-thread online softmax, block merge; image→token (4,096 queries, 11 keys): one thread per query and head; token self-attention: one thread per output |
| Token-side linear | one warp per output column for all 11 tokens at once, optional second input (the PE) for part of the columns, so k (with PE) and v (without) of the same tokens run as one launch |
| GroupNorm | block sums into two doubles, a one-thread kernel for mean and 1/σ, then a vectorised normalise + GELU |

`sam_bench --selftest` checks the GEMM and the flash attention against simple reference kernels on random
data; `check_layers.py` checks every layer against PyTorch.
