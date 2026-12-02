// Everything that is not a GEMM or an attention: pre-processing, norms, im2col for the 3x3 neck conv, the prompt
// encoder, the small token-side linear layers of the decoder, GroupNorm, the final mask product and the mask
// upscale + threshold.
#pragma once
#include "common.cuh"

// Image size and other per-call values live in device memory, so one captured CUDA graph serves every image.
struct DevParams {
  int src_h, src_w;   // decoded image size
  int best;           // index (0..2) of the chosen multimask output
  float score;        // its predicted IoU
};

// ------------------------------------------------------------------------------------------ pre-processing
// uint8 HWC RGB (any size) -> bilinear resize to 1024 x 1024 (PyTorch F.interpolate, align_corners=False),
// /255, ImageNet mean / std, written directly as FP16 patch vectors [4096][768] with K ordered (c, ky, kx): the
// A matrix of the patch-embedding GEMM. One thread per output pixel.
__global__ void preprocess_patches_kernel(const unsigned char* __restrict__ src, const DevParams* __restrict__ P,
                                          half* __restrict__ X) {
  const int S = 1024;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= S || y >= S) return;
  const int src_h = P->src_h, src_w = P->src_w;
  float sx = ((float)x + 0.5f) * ((float)src_w / (float)S) - 0.5f;
  float sy = ((float)y + 0.5f) * ((float)src_h / (float)S) - 0.5f;
  sx = fmaxf(sx, 0.f); sy = fmaxf(sy, 0.f);
  int x0 = (int)sx, y0 = (int)sy;
  int x1 = x0 + (x0 < src_w - 1 ? 1 : 0);
  int y1 = y0 + (y0 < src_h - 1 ? 1 : 0);
  float lx = sx - x0, ly = sy - y0;
  const unsigned char* r0 = src + (size_t)y0 * src_w * 3;
  const unsigned char* r1 = src + (size_t)y1 * src_w * 3;
  const float mean[3] = {0.485f, 0.456f, 0.406f};
  const float istd[3] = {1.f / 0.229f, 1.f / 0.224f, 1.f / 0.225f};
  size_t p = (size_t)(y >> 4) * 64 + (x >> 4);
  int k = (y & 15) * 16 + (x & 15);
#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float a = r0[x0 * 3 + c] * (1.f / 255.f), b = r0[x1 * 3 + c] * (1.f / 255.f);
    float cc = r1[x0 * 3 + c] * (1.f / 255.f), d = r1[x1 * 3 + c] * (1.f / 255.f);
    float v = (1.f - ly) * ((1.f - lx) * a + lx * b) + ly * ((1.f - lx) * cc + lx * d);
    X[p * 768 + c * 256 + k] = __float2half((v - mean[c]) * istd[c]);
  }
}

// ------------------------------------------------------------------------------------------ LayerNorm
// One warp per row of C (<= 512) values. Input FP32 (plus an optional second input added first). Any of the
// outputs may be null: out32 (may alias x), out16, and out16pe = FP16(normalised + pe[row]) for the decoder,
// whose next projections read both keys and keys + positional encoding.
__global__ void layernorm_kernel(const float* x, const float* __restrict__ w, const float* __restrict__ b, int rows,
                                 int C, float eps, float* out32, half* __restrict__ out16,
                                 const float* __restrict__ pe, half* __restrict__ out16pe) {
  int row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (row >= rows) return;
  const float* xr = x + (size_t)row * C;
  float v[16];
  const int per = C / 32;
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < per) { v[i] = xr[lane + 32 * i]; s += v[i]; }
  const float mean = warp_sum(s) / C;
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < per) { float d = v[i] - mean; ss += d * d; }
  const float rstd = rsqrtf(warp_sum(ss) / C + eps);
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (i < per) {
      int c = lane + 32 * i;
      float y = (v[i] - mean) * rstd * w[c] + b[c];
      size_t o = (size_t)row * C + c;
      if (out32) out32[o] = y;
      if (out16) out16[o] = __float2half(y);
      if (out16pe) out16pe[o] = __float2half(y + pe[o]);
    }
}

// ------------------------------------------------------------------------------------------ neck 3x3 conv
// im2col of a token-major 64 x 64 x 256 FP16 map for a 3x3 conv with padding 1: col[p][(ky*3+kx)*256 + ci].
// One thread per 8 channels (16 bytes).
__global__ void im2col3x3_kernel(const half* __restrict__ in, half* __restrict__ col) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;   // over 4096 * 9 * 32
  if (idx >= 4096 * 9 * 32) return;
  int c8 = idx & 31, t = idx >> 5;
  int tap = t % 9, p = t / 9;
  int y = p >> 6, x = p & 63;
  int yy = y + tap / 3 - 1, xx = x + tap % 3 - 1;
  uint4 v = make_uint4(0, 0, 0, 0);
  if (yy >= 0 && yy < 64 && xx >= 0 && xx < 64) v = reinterpret_cast<const uint4*>(in + ((size_t)yy * 64 + xx) * 256)[c8];
  reinterpret_cast<uint4*>(col + (size_t)p * 2304 + tap * 256)[c8] = v;
}

// ------------------------------------------------------------------------------------------ decoder setup
// keys = image embedding (optional copy), keys16 = FP16(keys), kpe16 = FP16(keys + dense PE).
__global__ void keys_init_kernel(const float* __restrict__ emb, const float* __restrict__ pe, float* __restrict__ keys,
                                 half* __restrict__ keys16, half* __restrict__ kpe16, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float e = emb[i];
  if (keys) keys[i] = e;
  keys16[i] = __float2half(e);
  kpe16[i] = __float2half(e + pe[i]);
}

// Prompt encoder + token assembly. tokens = [iou token, 4 mask tokens, 6 point embeddings] (11 x 256); the
// decoder also keeps a copy as the query positional encoding. Point embedding (EfficientSAM's PromptEncoder):
// coords + 0.5, / 1024, *2 - 1, @ gaussian [2,128], * 2 pi, [sin, cos], plus a learnt vector per label
// (-1 invalid / padding, 1 positive click, 2 box top-left, 3 box bottom-right; 0 = negative click adds nothing).
struct PromptWeights {
  const float *gauss, *invalid, *point, *tl, *br, *out_tokens;
};
__global__ void prompt_encode_kernel(const float* __restrict__ coords, const float* __restrict__ labels, int npts,
                                     PromptWeights pw, float* __restrict__ tokens, float* __restrict__ qpe) {
  int t = blockIdx.x, c = threadIdx.x;   // 11 blocks x 256 threads
  float v;
  if (t < 5) {
    v = pw.out_tokens[t * 256 + c];
  } else {
    int i = t - 5;
    float x = (coords[2 * i] + 0.5f) / 1024.f * 2.f - 1.f;
    float y = (coords[2 * i + 1] + 0.5f) / 1024.f * 2.f - 1.f;
    int f = c & 127;
    float a = 6.283185307179586f * (x * pw.gauss[f] + y * pw.gauss[128 + f]);
    v = c < 128 ? sinf(a) : cosf(a);
    float lab = labels[i];
    if (lab == -1.f) v += pw.invalid[c];
    else if (lab == 1.f) v += pw.point[c];
    else if (lab == 2.f) v += pw.tl[c];
    else if (lab == 3.f) v += pw.br[c];
  }
  tokens[t * 256 + c] = v;
  qpe[t * 256 + c] = v;
}

// out = a + b, element-wise (small token tensors)
__global__ void add_kernel(const float* a, const float* b, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = a[i] + b[i];
}

// Token-side linear layer: y[M,N] = act((x [+ x2]) W[N,K]^T + b) (+ resid), M <= 16. One warp per output
// column, the lanes split K, all M rows at once. x2 (the query positional encoding) is added to the input of the
// columns n < n_x2 only, so e.g. the k and v projections of the same tokens (k with PE, v without) run as one
// launch. With `sel` (device int), W, b and the input row are offset by sel * strideW / sel * N / sel * xrow:
// used to run only the hypernetwork MLP of the chosen mask.
__global__ void small_linear_kernel(const float* x, const float* x2, int n_x2, int ldx, const float* __restrict__ W,
                                    const float* __restrict__ b, const float* resid, float* y, int M, int N, int K,
                                    int act, const int* sel, long strideW, int xrow) {
  int n = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  int lane = threadIdx.x & 31;
  if (n >= N) return;
  if (sel) {
    int s = *sel;
    W += s * strideW;
    b += s * N;
    x += (size_t)s * xrow * ldx;
  }
  const bool use2 = x2 && n < n_x2;
  const float4* wr = reinterpret_cast<const float4*>(W + (size_t)n * K);
  float acc[16];
#pragma unroll
  for (int m = 0; m < 16; ++m) acc[m] = 0.f;
  // 16-byte loads, K % 128 == 0 (checked on the host); two iterations in flight for memory-level parallelism
#pragma unroll 2
  for (int k4 = lane; k4 < K / 4; k4 += 32) {
    const float4 w = __ldg(wr + k4);
#pragma unroll
    for (int m = 0; m < 16; ++m)
      if (m < M) {
        float4 v = reinterpret_cast<const float4*>(x + (size_t)m * ldx)[k4];
        if (use2) {
          float4 v2 = reinterpret_cast<const float4*>(x2 + (size_t)m * ldx)[k4];
          v.x += v2.x; v.y += v2.y; v.z += v2.z; v.w += v2.w;
        }
        acc[m] += w.x * v.x + w.y * v.y + w.z * v.z + w.w * v.w;
      }
  }
#pragma unroll
  for (int m = 0; m < 16; ++m) {
    if (m >= M) break;
    float v = warp_sum(acc[m]);
    if (lane == 0) {
      v += b[n];
      if (act) v = gelu(v);
      if (resid) v += resid[(size_t)m * N + n];
      y[(size_t)m * N + n] = v;
    }
  }
}

// ------------------------------------------------------------------------------------------ upscaling
// GroupNorm(1, C) over a whole map: sum and sum of squares into double accumulators (reset by the caller).
__global__ void sum_sq_kernel(const float* __restrict__ x, int n, double* acc) {
  float s = 0.f, ss = 0.f;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float v = x[i];
    s += v; ss += v * v;
  }
  s = warp_sum(s); ss = warp_sum(ss);
  __shared__ float sh[2][32];
  int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
  if (lane == 0) { sh[0][w] = s; sh[1][w] = ss; }
  __syncthreads();
  if (w == 0) {
    int nw = blockDim.x >> 5;
    s = lane < nw ? sh[0][lane] : 0.f;
    ss = lane < nw ? sh[1][lane] : 0.f;
    s = warp_sum(s); ss = warp_sum(ss);
    if (lane == 0) { atomicAdd(acc, (double)s); atomicAdd(acc + 1, (double)ss); }
  }
}
// mean and 1/std from the two sums, once (double arithmetic is slow on GeForce parts: keep it out of the
// element-wise kernel)
__global__ void groupnorm_stats_kernel(const double* __restrict__ acc, float* __restrict__ ms, int n, float eps) {
  double mean = acc[0] / n;
  double var = acc[1] / n - mean * mean;
  ms[0] = (float)mean;
  ms[1] = rsqrtf((float)var + eps);
}
// y16 = FP16(gelu((x - mean) * rstd * w[c] + b[c])), x channel-last with C channels, 4 values per thread
__global__ void groupnorm_gelu_kernel(const float* __restrict__ x, const float* __restrict__ ms,
                                      const float* __restrict__ w, const float* __restrict__ b, half* __restrict__ y,
                                      int n, int C) {
  int i = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  if (i >= n) return;
  const float mean = ms[0], rstd = ms[1];
  float4 v = *reinterpret_cast<const float4*>(x + i);
  int c = i % C;
  float r0 = gelu((v.x - mean) * rstd * w[c] + b[c]);
  float r1 = gelu((v.y - mean) * rstd * w[c + 1] + b[c + 1]);
  float r2 = gelu((v.z - mean) * rstd * w[c + 2] + b[c + 2]);
  float r3 = gelu((v.w - mean) * rstd * w[c + 3] + b[c + 3]);
  __half2* o = reinterpret_cast<__half2*>(y + i);
  o[0] = __floats2half2_rn(r0, r1);
  o[1] = __floats2half2_rn(r2, r3);
}

// Pick the multimask output with the highest predicted IoU among masks 1..3 (EfficientSAM's choice).
__global__ void select_best_kernel(const float* __restrict__ iou, DevParams* P) {
  int best = 0;
  float v = iou[1];
  for (int i = 1; i < 3; ++i)
    if (iou[1 + i] > v) { v = iou[1 + i]; best = i; }
  P->best = best;
  P->score = v;
}

// logits[p] = hyper[32] . up[p][32] for the 256 x 256 upscaled map.
__global__ void mask_product_kernel(const float* __restrict__ hyper, const float* __restrict__ up,
                                    float* __restrict__ logits, int n) {
  __shared__ float h[32];
  if (threadIdx.x < 32) h[threadIdx.x] = hyper[threadIdx.x];
  __syncthreads();
  int p = blockIdx.x * blockDim.x + threadIdx.x;
  if (p >= n) return;
  const float4* u = reinterpret_cast<const float4*>(up + (size_t)p * 32);
  float a = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float4 v = u[i];
    a += h[4 * i] * v.x + h[4 * i + 1] * v.y + h[4 * i + 2] * v.z + h[4 * i + 3] * v.w;
  }
  logits[p] = a;
}

// ------------------------------------------------------------------------------------------ post-processing
// 256 x 256 logits -> uint8 mask at the image size: bicubic (A = -0.75, PyTorch F.interpolate,
// align_corners=False, taps clamped at the borders) and threshold at 0. Same arithmetic as the upsample_mask
// kernel of ../cuda/kernels.cu, which is bit-exact with PyTorch. Grid covers the largest image; the real size
// comes from DevParams.
__device__ __forceinline__ float cubic1(float x, float A) { return ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f; }
__device__ __forceinline__ float cubic2(float x, float A) { return ((A * x - 5.f * A) * x + 8.f * A) * x - 4.f * A; }
__global__ void upsample_mask_kernel(const float* __restrict__ logits, const DevParams* __restrict__ P,
                                     unsigned char* __restrict__ mask) {
  const int in_h = 256, in_w = 256;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int h = P->src_h, w = P->src_w;
  if (x >= w || y >= h) return;
  const float A = -0.75f;
  float sx = ((float)x + 0.5f) * ((float)in_w / (float)w) - 0.5f;
  float sy = ((float)y + 0.5f) * ((float)in_h / (float)h) - 0.5f;
  int ix = (int)floorf(sx), iy = (int)floorf(sy);
  float tx = sx - ix, ty = sy - iy;
  float wx[4] = {cubic2(tx + 1.f, A), cubic1(tx, A), cubic1(1.f - tx, A), cubic2(2.f - tx, A)};
  float wy[4] = {cubic2(ty + 1.f, A), cubic1(ty, A), cubic1(1.f - ty, A), cubic2(2.f - ty, A)};
  float v = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    int yy = min(max(iy - 1 + j, 0), in_h - 1);
    const float* row = logits + (size_t)yy * in_w;
    float r = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      int xx = min(max(ix - 1 + i, 0), in_w - 1);
      r += row[xx] * wx[i];
    }
    v += r * wy[j];
  }
  mask[(size_t)y * w + x] = v > 0.f ? 1 : 0;
}
