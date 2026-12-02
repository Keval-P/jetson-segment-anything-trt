// Tensor-core GEMM: C[M,N] = A[M,K] * W[N,K]^T, A and W FP16 row-major, FP32 accumulation, with the epilogue
// (bias, GELU, residual add, head scatter for QKV, 2x2 scatter for transposed convs) fused into the store.
//
// Block tile BM x BN x 32, 8 warps (4 along M x 2 along N), 3-stage cp.async pipeline, ldmatrix fragment loads,
// mma.sync m16n8k16. Shared-memory rows are padded to 40 halves (80 bytes) so ldmatrix reads 8 rows without bank
// conflicts. Every shape in this network is a multiple of the tile (M = 4096 or 16384 tokens / pixels, N and K
// multiples of 64 and 32), which the host side checks; no bounds checks in the inner loop.
#pragma once
#include "common.cuh"

enum Epi {
  EPI_F16 = 0,         // out16 = acc + bias
  EPI_F16_GELU,        // out16 = gelu(acc + bias)
  EPI_RESID_F32,       // out32 += acc + bias            (residual add in place)
  EPI_F32,             // out32 = acc + bias (+ aux)     (aux: position embedding for the patch embedding)
  EPI_QKV,             // fused QKV: q / k / v written head-major [3][H][M][64] in FP16
  EPI_CONVT_F32,       // transposed conv 2x2 stride 2, out32 at the upscaled position
  EPI_CONVT_GELU_F32,  // same, with GELU
};

struct GemmArgs {
  const half* A;
  const half* W;
  int M, N, K;
  const float* bias;  // [N] or nullptr (for the convT epilogues: [Co])
  half* out16;
  float* out32;
  const float* aux;   // EPI_F32: added element-wise ([M, N])
  int p0, p1;         // EPI_QKV: p0 = heads, p1 = model dim; EPI_CONVT*: p0 = Co, p1 = input width
};

// Stores two neighbouring output columns (n, n+1) of row m.
template <int EPI>
__device__ __forceinline__ void epi_store(const GemmArgs& g, int m, int n, float v0, float v1) {
  if (EPI == EPI_CONVT_F32 || EPI == EPI_CONVT_GELU_F32) {
    const int Co = g.p0, Win = g.p1;
    const int q = n / Co, co = n - q * Co;  // n, n+1 lie in the same (dy, dx) block since Co is even
    const int dy = q >> 1, dx = q & 1;
    const int y = m / Win, x = m - y * Win;
    v0 += g.bias[co];
    v1 += g.bias[co + 1];
    if (EPI == EPI_CONVT_GELU_F32) { v0 = gelu(v0); v1 = gelu(v1); }
    size_t o = ((size_t)(2 * y + dy) * (2 * Win) + 2 * x + dx) * Co + co;
    *reinterpret_cast<float2*>(g.out32 + o) = make_float2(v0, v1);
    return;
  }
  if (g.bias) { v0 += g.bias[n]; v1 += g.bias[n + 1]; }
  if (EPI == EPI_F16 || EPI == EPI_F16_GELU) {
    if (EPI == EPI_F16_GELU) { v0 = gelu(v0); v1 = gelu(v1); }
    *reinterpret_cast<__half2*>(g.out16 + (size_t)m * g.N + n) = __floats2half2_rn(v0, v1);
  } else if (EPI == EPI_RESID_F32) {
    float2* p = reinterpret_cast<float2*>(g.out32 + (size_t)m * g.N + n);
    float2 r = *p;
    *p = make_float2(r.x + v0, r.y + v1);
  } else if (EPI == EPI_F32) {
    size_t o = (size_t)m * g.N + n;
    if (g.aux) { v0 += g.aux[o]; v1 += g.aux[o + 1]; }
    *reinterpret_cast<float2*>(g.out32 + o) = make_float2(v0, v1);
  } else if (EPI == EPI_QKV) {
    const int H = g.p0, D = g.p1;
    const int which = n / D, r = n - which * D, h = r >> 6, d = r & 63;
    size_t o = (((size_t)which * H + h) * g.M + m) * 64 + d;
    *reinterpret_cast<__half2*>(g.out16 + o) = __floats2half2_rn(v0, v1);
  }
}

constexpr int GEMM_BK = 32, GEMM_PAD = 40, GEMM_STAGES = 3, GEMM_THREADS = 256;

template <int BM, int BN>
constexpr int gemm_smem_bytes() { return GEMM_STAGES * (BM + BN) * GEMM_PAD * 2; }

template <int BM, int BN, int EPI>
__global__ void __launch_bounds__(GEMM_THREADS) gemm_kernel(GemmArgs g) {
  constexpr int WM = BM / 4, WN = BN / 2, MT = WM / 16, NT = WN / 8;
  extern __shared__ __align__(16) half smem[];
  half* sA = smem;                                   // [STAGES][BM][PAD]
  half* sB = smem + GEMM_STAGES * BM * GEMM_PAD;     // [STAGES][BN][PAD]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm0 = (warp & 3) * WM, wn0 = (warp >> 2) * WN;
  const int bm0 = blockIdx.y * BM, bn0 = blockIdx.x * BN;
  const half* A = g.A + (size_t)bm0 * g.K;
  const half* W = g.W + (size_t)bn0 * g.K;
  const int KT = g.K / GEMM_BK;

  auto load = [&](int stage, int kt) {
    const int k0 = kt * GEMM_BK;
    half* a = sA + stage * BM * GEMM_PAD;
    half* b = sB + stage * BN * GEMM_PAD;
#pragma unroll
    for (int i = tid; i < BM * 4; i += GEMM_THREADS) {
      int r = i >> 2, c = (i & 3) * 8;
      cp_async16(a + r * GEMM_PAD + c, A + (size_t)r * g.K + k0 + c);
    }
#pragma unroll
    for (int i = tid; i < BN * 4; i += GEMM_THREADS) {
      int r = i >> 2, c = (i & 3) * 8;
      cp_async16(b + r * GEMM_PAD + c, W + (size_t)r * g.K + k0 + c);
    }
  };

  float acc[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

#pragma unroll
  for (int s = 0; s < GEMM_STAGES - 1; ++s) {
    if (s < KT) load(s, s);
    cp_async_commit();
  }
  for (int kt = 0; kt < KT; ++kt) {
    cp_async_wait<GEMM_STAGES - 2>();
    __syncthreads();
    int nk = kt + GEMM_STAGES - 1;
    if (nk < KT) load(nk % GEMM_STAGES, nk);
    cp_async_commit();
    const half* a = sA + (kt % GEMM_STAGES) * BM * GEMM_PAD;
    const half* b = sB + (kt % GEMM_STAGES) * BN * GEMM_PAD;
#pragma unroll
    for (int kk = 0; kk < GEMM_BK; kk += 16) {
      unsigned af[MT][4], bf[NT][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        ldmatrix_x4(af[mt], a + (wm0 + mt * 16 + (lane & 15)) * GEMM_PAD + kk + (lane >> 4) * 8);
#pragma unroll
      for (int np = 0; np < NT / 2; ++np) {
        unsigned r[4];
        ldmatrix_x4(r, b + (wn0 + np * 16 + (lane & 7) + ((lane >> 4) << 3)) * GEMM_PAD + kk + ((lane >> 3) & 1) * 8);
        bf[2 * np][0] = r[0]; bf[2 * np][1] = r[1];
        bf[2 * np + 1][0] = r[2]; bf[2 * np + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) mma16816(acc[mt][nt], af[mt], bf[nt]);
    }
  }
  cp_async_wait<0>();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      int m = bm0 + wm0 + mt * 16 + (lane >> 2);
      int n = bn0 + wn0 + nt * 8 + (lane & 3) * 2;
      epi_store<EPI>(g, m, n, acc[mt][nt][0], acc[mt][nt][1]);
      epi_store<EPI>(g, m + 8, n, acc[mt][nt][2], acc[mt][nt][3]);
    }
}

// The epilogue alone, over an FP32 product computed by someone else (the cuBLAS ablation).
template <int EPI>
__global__ void epilogue_kernel(GemmArgs g, const float* __restrict__ C) {
  size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 2;
  if (i >= (size_t)g.M * g.N) return;
  int m = (int)(i / g.N), n = (int)(i % g.N);
  epi_store<EPI>(g, m, n, C[i], C[i + 1]);
}

template <int BM, int BN, int EPI>
static void launch_gemm_tile(const GemmArgs& g, cudaStream_t s) {
  constexpr int smem = gemm_smem_bytes<BM, BN>();
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(gemm_kernel<BM, BN, EPI>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    attr = true;
  }
  dim3 grid(g.N / BN, g.M / BM);
  gemm_kernel<BM, BN, EPI><<<grid, GEMM_THREADS, smem, s>>>(g);
}

template <int EPI>
static void launch_gemm_epi(const GemmArgs& g, cudaStream_t s, int n_sm) {
  if (g.M % 64 || g.N % 64 || g.K % GEMM_BK) {
    fprintf(stderr, "gemm: unsupported shape M=%d N=%d K=%d\n", g.M, g.N, g.K);
    exit(1);
  }
  static int force = getenv("SAM_GEMM_TILE") ? atoi(getenv("SAM_GEMM_TILE")) : 0;   // tuning: 1/2/3
  if (force == 1 && g.N % 128 == 0 && g.M % 128 == 0) return launch_gemm_tile<128, 128, EPI>(g, s);
  if (force == 2 && g.M % 128 == 0) return launch_gemm_tile<128, 64, EPI>(g, s);
  if (force == 3) return launch_gemm_tile<64, 64, EPI>(g, s);
  // Measured on the RTX 3050 (18 SMs): with K <= 768 the 64 x 64 tile wins every shape here (more blocks, the
  // short K loop does not amortise a bigger tile); the K = 2304 neck conv prefers 128 x 64.
  if (g.K >= 1024 && g.M % 128 == 0 && (long)(g.M / 128) * (g.N / 64) >= 2 * n_sm) launch_gemm_tile<128, 64, EPI>(g, s);
  else launch_gemm_tile<64, 64, EPI>(g, s);
}

static void launch_gemm(int epi, const GemmArgs& g, cudaStream_t s, int n_sm) {
  switch (epi) {
    case EPI_F16: launch_gemm_epi<EPI_F16>(g, s, n_sm); break;
    case EPI_F16_GELU: launch_gemm_epi<EPI_F16_GELU>(g, s, n_sm); break;
    case EPI_RESID_F32: launch_gemm_epi<EPI_RESID_F32>(g, s, n_sm); break;
    case EPI_F32: launch_gemm_epi<EPI_F32>(g, s, n_sm); break;
    case EPI_QKV: launch_gemm_epi<EPI_QKV>(g, s, n_sm); break;
    case EPI_CONVT_F32: launch_gemm_epi<EPI_CONVT_F32>(g, s, n_sm); break;
    case EPI_CONVT_GELU_F32: launch_gemm_epi<EPI_CONVT_GELU_F32>(g, s, n_sm); break;
  }
}

static void launch_epilogue(int epi, const GemmArgs& g, const float* C, cudaStream_t s) {
  size_t pairs = (size_t)g.M * g.N / 2;
  int blocks = (int)((pairs + 255) / 256);
  switch (epi) {
    case EPI_F16: epilogue_kernel<EPI_F16><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_F16_GELU: epilogue_kernel<EPI_F16_GELU><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_RESID_F32: epilogue_kernel<EPI_RESID_F32><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_F32: epilogue_kernel<EPI_F32><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_QKV: epilogue_kernel<EPI_QKV><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_CONVT_F32: epilogue_kernel<EPI_CONVT_F32><<<blocks, 256, 0, s>>>(g, C); break;
    case EPI_CONVT_GELU_F32: epilogue_kernel<EPI_CONVT_GELU_F32><<<blocks, 256, 0, s>>>(g, C); break;
  }
}
