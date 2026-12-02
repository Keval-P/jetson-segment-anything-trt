// Attention kernels.
//
// flash_attn_kernel: the encoder's global self-attention over all 4,096 tokens, head dim 64, FlashAttention-2
//   style. One block = 64 queries of one head, 4 warps x 16 query rows. K and V tiles of 64 keys stream through
//   shared memory (cp.async, double buffered); S = Q K^T and O += P V run on mma.sync m16n8k16 with FP32
//   accumulators; the softmax is online (running max and sum per row, in registers, base-2 exponent with the
//   1/sqrt(d) scale folded in). P never leaves registers: the S accumulators of two neighbouring 8-key tiles are
//   exactly the A fragment of the next mma. The 4096 x 4096 score matrix is never written anywhere.
//   Q, K, V: FP16 [H][N][64] (written so by the QKV GEMM epilogue); out: FP16 [N][H*64].
//
// The decoder's attentions are tiny on one side (11 prompt tokens), so they get plain SIMT kernels:
//   attn_tok2img: 11 queries x 4096 keys, one block per (query, head), online softmax per thread + block merge
//   attn_img2tok: 4096 queries x 11 keys, one thread per (query, head)
//   attn_tokens : 11 x 11 self-attention of the prompt tokens
#pragma once
#include "common.cuh"

constexpr int FA_BK = 64, FA_D = 64, FA_PAD = 72;

// WARPS warps x 16 query rows per block (4 -> 64 queries, 8 -> 128 queries). Shared memory: K0, V0, K1, V1
// tiles of 64 x 64 (+pad); the Q tile is staged in the K1/V1 half before the first K/V tile 1 lands there.
// F16ACC: S = QK^T and each 64-key tile of PV accumulate in FP16 on the tensor cores (the tile's PV is then added
// to the FP32 output accumulator); the default accumulates everything in FP32.
template <int WARPS, bool F16ACC = false>
__global__ void __launch_bounds__(WARPS * 32) flash_attn_kernel(const half* __restrict__ Q, const half* __restrict__ K,
                                                                 const half* __restrict__ V, half* __restrict__ out,
                                                                 int N, int H, float scale_log2) {
  constexpr int BQ = WARPS * 16, T = WARPS * 32, TILE = FA_BK * FA_PAD;
  static_assert(BQ <= 2 * FA_BK, "Q tile must fit in the second K/V buffer");
  __shared__ __align__(16) half sm[4 * TILE];
  half* sQ = sm + 2 * TILE;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int h = blockIdx.y, q0 = blockIdx.x * BQ;
  const half* Qh = Q + ((size_t)h * N + q0) * FA_D;
  const half* Kh = K + (size_t)h * N * FA_D;
  const half* Vh = V + (size_t)h * N * FA_D;

  auto load_rows = [&](half* dst, const half* src, int rows) {   // rows x 64 halves, 16 B per cp.async
    for (int i = tid; i < rows * 8; i += T) {
      int r = i >> 3, c = (i & 7) * 8;
      cp_async16(dst + r * FA_PAD + c, src + (size_t)r * FA_D + c);
    }
  };
  load_rows(sQ, Qh, BQ);
  load_rows(sm, Kh, FA_BK);
  load_rows(sm + TILE, Vh, FA_BK);
  cp_async_commit();

  unsigned qf[4][4];
  float o[8][4];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;   // rows lane/4 and lane/4 + 8
  const int nt = N / FA_BK;

  for (int j = 0; j < nt; ++j) {
    cp_async_wait<0>();
    __syncthreads();
    if (j == 0) {
#pragma unroll
      for (int kc = 0; kc < 4; ++kc)
        ldmatrix_x4(qf[kc], sQ + (warp * 16 + (lane & 15)) * FA_PAD + kc * 16 + (lane >> 4) * 8);
      __syncthreads();   // every warp has its Q fragments before tile 1 overwrites the staging area
    }
    if (j + 1 < nt) {
      half* nb = sm + ((j + 1) & 1) * 2 * TILE;
      load_rows(nb, Kh + (size_t)(j + 1) * FA_BK * FA_D, FA_BK);
      load_rows(nb + TILE, Vh + (size_t)(j + 1) * FA_BK * FA_D, FA_BK);
    }
    cp_async_commit();
    const half* k = sm + (j & 1) * 2 * TILE;
    const half* v = k + TILE;
    // S = Q K^T for 64 keys: 8 tiles of 16 x 8
    float s[8][4];
    if constexpr (F16ACC) {
      unsigned sh[8][2];
#pragma unroll
      for (int i = 0; i < 8; ++i) sh[i][0] = sh[i][1] = 0u;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          unsigned r[4];
          ldmatrix_x4(r, k + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * FA_PAD + kc * 16 + ((lane >> 3) & 1) * 8);
          mma16816_h(sh[2 * np], qf[kc], r);
          mma16816_h(sh[2 * np + 1], qf[kc], r + 2);
        }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 a = __half22float2(*reinterpret_cast<__half2*>(&sh[i][0]));
        float2 b = __half22float2(*reinterpret_cast<__half2*>(&sh[i][1]));
        s[i][0] = a.x; s[i][1] = a.y; s[i][2] = b.x; s[i][3] = b.y;
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
      for (int kc = 0; kc < 4; ++kc)
#pragma unroll
        for (int np = 0; np < 4; ++np) {
          unsigned r[4];
          ldmatrix_x4(r, k + (np * 16 + (lane & 7) + ((lane >> 4) << 3)) * FA_PAD + kc * 16 + ((lane >> 3) & 1) * 8);
          mma16816(s[2 * np], qf[kc], r);
          mma16816(s[2 * np + 1], qf[kc], r + 2);
        }
    }
    // online softmax
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      s[i][0] *= scale_log2; s[i][1] *= scale_log2; s[i][2] *= scale_log2; s[i][3] *= scale_log2;
      mx0 = fmaxf(mx0, fmaxf(s[i][0], s[i][1]));
      mx1 = fmaxf(mx1, fmaxf(s[i][2], s[i][3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
    const float c0 = exp2f(m0 - mx0), c1 = exp2f(m1 - mx1);
    m0 = mx0; m1 = mx1;
    l0 *= c0; l1 *= c1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      o[i][0] *= c0; o[i][1] *= c0; o[i][2] *= c1; o[i][3] *= c1;
      s[i][0] = exp2f(s[i][0] - mx0); s[i][1] = exp2f(s[i][1] - mx0);
      s[i][2] = exp2f(s[i][2] - mx1); s[i][3] = exp2f(s[i][3] - mx1);
      l0 += s[i][0] + s[i][1];
      l1 += s[i][2] + s[i][3];
    }
    // O += P V
    unsigned oh[8][2];
    if constexpr (F16ACC) {
#pragma unroll
      for (int i = 0; i < 8; ++i) oh[i][0] = oh[i][1] = 0u;
    }
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
      unsigned a[4];
      a[0] = pack_half2(s[2 * kc][0], s[2 * kc][1]);
      a[1] = pack_half2(s[2 * kc][2], s[2 * kc][3]);
      a[2] = pack_half2(s[2 * kc + 1][0], s[2 * kc + 1][1]);
      a[3] = pack_half2(s[2 * kc + 1][2], s[2 * kc + 1][3]);
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        unsigned r[4];
        ldmatrix_x4_trans(r, v + (kc * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * FA_PAD + dp * 16 + (lane >> 4) * 8);
        if constexpr (F16ACC) {
          mma16816_h(oh[2 * dp], a, r);
          mma16816_h(oh[2 * dp + 1], a, r + 2);
        } else {
          mma16816(o[2 * dp], a, r);
          mma16816(o[2 * dp + 1], a, r + 2);
        }
      }
    }
    if constexpr (F16ACC) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float2 a = __half22float2(*reinterpret_cast<__half2*>(&oh[i][0]));
        float2 b = __half22float2(*reinterpret_cast<__half2*>(&oh[i][1]));
        o[i][0] += a.x; o[i][1] += a.y; o[i][2] += b.x; o[i][3] += b.y;
      }
    }
  }
  l0 += __shfl_xor_sync(0xffffffffu, l0, 1);
  l0 += __shfl_xor_sync(0xffffffffu, l0, 2);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 1);
  l1 += __shfl_xor_sync(0xffffffffu, l1, 2);
  const float i0 = 1.f / l0, i1 = 1.f / l1;
  const int row = q0 + warp * 16 + (lane >> 2);   // BQ-row block
  const int C = H * FA_D;
#pragma unroll
  for (int dt = 0; dt < 8; ++dt) {
    int d = h * FA_D + dt * 8 + (lane & 3) * 2;
    *reinterpret_cast<__half2*>(out + (size_t)row * C + d) = __floats2half2_rn(o[dt][0] * i0, o[dt][1] * i0);
    *reinterpret_cast<__half2*>(out + (size_t)(row + 8) * C + d) = __floats2half2_rn(o[dt][2] * i1, o[dt][3] * i1);
  }
}

// Reference attention for the encoder (one thread per query row and head, scores in global memory): used only by
// the self-test that checks the flash kernel.
__global__ void naive_attn_kernel(const half* Q, const half* K, const half* V, half* out, float* S, int N, int H,
                                  float scale) {
  int q = blockIdx.x * blockDim.x + threadIdx.x, h = blockIdx.y;
  if (q >= N) return;
  const half* qp = Q + ((size_t)h * N + q) * 64;
  float* s = S + ((size_t)h * N + q) * N;
  float mx = -INFINITY;
  for (int k = 0; k < N; ++k) {
    const half* kp = K + ((size_t)h * N + k) * 64;
    float a = 0.f;
    for (int d = 0; d < 64; ++d) a += __half2float(qp[d]) * __half2float(kp[d]);
    s[k] = a * scale;
    mx = fmaxf(mx, s[k]);
  }
  float sum = 0.f;
  for (int k = 0; k < N; ++k) { s[k] = __expf(s[k] - mx); sum += s[k]; }
  for (int d = 0; d < 64; ++d) {
    float a = 0.f;
    for (int k = 0; k < N; ++k) a += s[k] * __half2float(V[((size_t)h * N + k) * 64 + d]);
    out[(size_t)q * H * 64 + h * 64 + d] = __float2half(a / sum);
  }
}

// ------------------------------------------------------------------------------------------------ decoder
// Tokens attend to the image. q: [Mq, H*16] f32, K/V: f16 rows of stride ldk / ldv (head h at column h*16).
// One block per (query, head), 256 threads, each thread an online softmax over its share of the 4096 keys,
// then merged across the block.
__global__ void __launch_bounds__(256) attn_tok2img_kernel(const float* __restrict__ q, const half* __restrict__ K,
                                                           int ldk, const half* __restrict__ V, int ldv,
                                                           float* __restrict__ out, int Nk, int H, float scale) {
  const int qi = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
  const int C = H * 16;
  float qv[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) qv[d] = q[qi * C + h * 16 + d] * scale;
  float m = -INFINITY, l = 0.f, acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = 0.f;
#pragma unroll 4
  for (int k = tid; k < Nk; k += 256) {
    const uint4* kp = reinterpret_cast<const uint4*>(K + (size_t)k * ldk + h * 16);
    uint4 k0 = kp[0], k1 = kp[1];
    const half* kh0 = reinterpret_cast<const half*>(&k0);
    const half* kh1 = reinterpret_cast<const half*>(&k1);
    float s = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) s += qv[d] * __half2float(kh0[d]) + qv[d + 8] * __half2float(kh1[d]);
    float mn = fmaxf(m, s);
    float c = __expf(m - mn), p = __expf(s - mn);
    l = l * c + p;
    const uint4* vp = reinterpret_cast<const uint4*>(V + (size_t)k * ldv + h * 16);
    uint4 v0 = vp[0], v1 = vp[1];
    const half* vh0 = reinterpret_cast<const half*>(&v0);
    const half* vh1 = reinterpret_cast<const half*>(&v1);
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      acc[d] = acc[d] * c + p * __half2float(vh0[d]);
      acc[d + 8] = acc[d + 8] * c + p * __half2float(vh1[d]);
    }
    m = mn;
  }
  // merge: warp level, then across the 8 warps
  __shared__ float sm[8], sl[8], sacc[8][16];
  const int lane = tid & 31, w = tid >> 5;
  float mw = warp_max(m);
  float c = (m == -INFINITY) ? 0.f : __expf(m - mw);
  l = warp_sum(l * c);
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = warp_sum(acc[d] * c);
  if (lane == 0) {
    sm[w] = mw; sl[w] = l;
#pragma unroll
    for (int d = 0; d < 16; ++d) sacc[w][d] = acc[d];
  }
  __syncthreads();
  if (tid < 16) {
    float mt = -INFINITY;
    for (int i = 0; i < 8; ++i) mt = fmaxf(mt, sm[i]);
    float lt = 0.f, a = 0.f;
    for (int i = 0; i < 8; ++i) {
      float ci = __expf(sm[i] - mt);
      lt += sl[i] * ci;
      a += sacc[i][tid] * ci;
    }
    out[qi * C + h * 16 + tid] = a / lt;
  }
}

// The image attends to the tokens. Q: f16 rows of stride ldq (head h at column h*16), k/v: f32 rows of stride
// ldkv, H*16 columns (Nk <= 16), out: f16 [Nq, H*16]. One thread per (query, head).
__global__ void attn_img2tok_kernel(const half* __restrict__ Q, int ldq, const float* __restrict__ k,
                                    const float* __restrict__ v, int ldkv, half* __restrict__ out, int Nq, int Nk,
                                    int H, float scale) {
  __shared__ float sk[16 * 128], sv[16 * 128];
  const int C = H * 16;
  for (int i = threadIdx.x; i < Nk * C; i += blockDim.x) {
    int r = i / C, c = i - r * C;
    sk[i] = k[r * ldkv + c];
    sv[i] = v[r * ldkv + c];
  }
  __syncthreads();
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Nq * H) return;
  const int qi = idx / H, h = idx - qi * H;
  float qv[16];
  const uint4* qp = reinterpret_cast<const uint4*>(Q + (size_t)qi * ldq + h * 16);
  uint4 a0 = qp[0], a1 = qp[1];
  const half* q0 = reinterpret_cast<const half*>(&a0);
  const half* q1 = reinterpret_cast<const half*>(&a1);
#pragma unroll
  for (int d = 0; d < 8; ++d) { qv[d] = __half2float(q0[d]) * scale; qv[d + 8] = __half2float(q1[d]) * scale; }
  // single pass, online softmax (no per-key array, so nothing goes to local memory)
  float mx = -INFINITY, sum = 0.f, acc[16];
#pragma unroll
  for (int d = 0; d < 16; ++d) acc[d] = 0.f;
  for (int j = 0; j < Nk; ++j) {
    float a = 0.f;
#pragma unroll
    for (int d = 0; d < 16; ++d) a += qv[d] * sk[j * C + h * 16 + d];
    float mn = fmaxf(mx, a), c = __expf(mx - mn), p = __expf(a - mn);
    sum = sum * c + p;
#pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = acc[d] * c + p * sv[j * C + h * 16 + d];
    mx = mn;
  }
  float inv = 1.f / sum;
  __half2* op = reinterpret_cast<__half2*>(out + (size_t)qi * C + h * 16);
#pragma unroll
  for (int d = 0; d < 8; ++d) op[d] = __floats2half2_rn(acc[2 * d] * inv, acc[2 * d + 1] * inv);
}

// Self-attention among the prompt tokens: q/k/v f32 rows of stride ld, C columns, N <= 16 rows, head dim
// C / H. One thread per (query, head, output dim).
__global__ void attn_tokens_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                   const float* __restrict__ v, int ld, float* __restrict__ out, int N, int C, int H) {
  const int hd = C / H;
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= N * C) return;
  const int qi = idx / C, cc = idx - qi * C, h = cc / hd;
  const float scale = rsqrtf((float)hd);
  float mx = -INFINITY, sum = 0.f, acc = 0.f;
  for (int j = 0; j < N; ++j) {
    float a = 0.f;
    for (int d = 0; d < hd; ++d) a += q[qi * ld + h * hd + d] * k[j * ld + h * hd + d];
    a *= scale;
    float mn = fmaxf(mx, a), c = __expf(mx - mn), p = __expf(a - mn);
    sum = sum * c + p;
    acc = acc * c + p * v[j * ld + cc];
    mx = mn;
  }
  out[idx] = acc / sum;
}
