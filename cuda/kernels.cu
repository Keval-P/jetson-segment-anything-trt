// Pre- and post-processing kernels for promptable segmentation (steps 4-6). Compiled at run time with NVRTC
// through CuPy (sam_kernels.py); everything stays in device memory between the kernels and the TensorRT engines.
//
//   preprocess        uint8 HWC RGB  -> float32 NCHW 1x3xSxS, bilinear resize + normalise (+ optional padding)
//   upsample_mask     float32 B x 256 x 256 logits -> uint8 B x H x W binary mask, bilinear or bicubic, threshold
//                     at 0, with mask area and bounding box per prompt (warp-aggregated atomics)
//   cc_*              8-connected component labelling of one binary mask (union-find, Playne & Hawick 2018),
//                     number of components and area of the largest one
//
// Interpolation follows PyTorch F.interpolate(align_corners=False): source = (dst + 0.5) * in/out - 0.5,
// bilinear clamps the source coordinate at 0, bicubic uses A = -0.75 and clamps the taps at the borders.

extern "C" {

// ------------------------------------------------------------------------------------------ pre-processing
// Resize (src_w x src_h) to (new_w x new_h) and place it at the top-left of an out_size x out_size canvas;
// pixels outside are 0 after normalisation (SAM-1 style padding). With new_w = new_h = out_size this is the
// plain stretch that SAM 2 and EfficientSAM use.
__global__ void preprocess(const unsigned char* __restrict__ src, int src_h, int src_w, int src_pitch,
                           float* __restrict__ dst, int out_size, int new_h, int new_w,
                           float m0, float m1, float m2, float is0, float is1, float is2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= out_size || y >= out_size) return;
    size_t plane = (size_t)out_size * out_size;
    size_t o = (size_t)y * out_size + x;
    if (x >= new_w || y >= new_h) {
        dst[o] = 0.f; dst[o + plane] = 0.f; dst[o + 2 * plane] = 0.f;
        return;
    }
    float sx = ((float)x + 0.5f) * ((float)src_w / (float)new_w) - 0.5f;
    float sy = ((float)y + 0.5f) * ((float)src_h / (float)new_h) - 0.5f;
    sx = fmaxf(sx, 0.f); sy = fmaxf(sy, 0.f);
    int x0 = (int)sx, y0 = (int)sy;
    int x1 = x0 + (x0 < src_w - 1 ? 1 : 0);
    int y1 = y0 + (y0 < src_h - 1 ? 1 : 0);
    float lx = sx - x0, ly = sy - y0;
    const unsigned char* r0 = src + (size_t)y0 * src_pitch;
    const unsigned char* r1 = src + (size_t)y1 * src_pitch;
    float v[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) {
        float a = r0[x0 * 3 + c] * (1.f / 255.f), b = r0[x1 * 3 + c] * (1.f / 255.f);
        float cc = r1[x0 * 3 + c] * (1.f / 255.f), d = r1[x1 * 3 + c] * (1.f / 255.f);
        v[c] = (1.f - ly) * ((1.f - lx) * a + lx * b) + ly * ((1.f - lx) * cc + lx * d);
    }
    dst[o] = (v[0] - m0) * is0;
    dst[o + plane] = (v[1] - m1) * is1;
    dst[o + 2 * plane] = (v[2] - m2) * is2;
}

// ------------------------------------------------------------------------------------------ post-processing
__device__ __forceinline__ float cubic1(float x) {  // |x| <= 1
    const float A = -0.75f;
    return ((A + 2.f) * x - (A + 3.f)) * x * x + 1.f;
}
__device__ __forceinline__ float cubic2(float x) {  // 1 < |x| < 2
    const float A = -0.75f;
    return ((A * x - 5.f * A) * x + 8.f * A) * x - 4.f * A;
}

// stats per prompt: [area, min_x, min_y, max_x, max_y] (int32); caller sets them to {0, BIG, BIG, -1, -1}
__global__ void upsample_mask(const float* __restrict__ logits, int in_h, int in_w,
                              unsigned char* __restrict__ out, int out_h, int out_w, int bicubic,
                              int* __restrict__ stats) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int b = blockIdx.z;
    bool inside = x < out_w && y < out_h;
    const float* L = logits + (size_t)b * in_h * in_w;
    float v = 0.f;
    if (inside) {
        float scx = (float)in_w / (float)out_w, scy = (float)in_h / (float)out_h;
        float sx = ((float)x + 0.5f) * scx - 0.5f;
        float sy = ((float)y + 0.5f) * scy - 0.5f;
        if (!bicubic) {
            sx = fmaxf(sx, 0.f); sy = fmaxf(sy, 0.f);
            int x0 = (int)sx, y0 = (int)sy;
            int x1 = x0 + (x0 < in_w - 1 ? 1 : 0);
            int y1 = y0 + (y0 < in_h - 1 ? 1 : 0);
            float lx = sx - x0, ly = sy - y0;
            v = (1.f - ly) * ((1.f - lx) * L[y0 * in_w + x0] + lx * L[y0 * in_w + x1]) +
                ly * ((1.f - lx) * L[y1 * in_w + x0] + lx * L[y1 * in_w + x1]);
        } else {
            int ix = (int)floorf(sx), iy = (int)floorf(sy);
            float tx = sx - ix, ty = sy - iy;
            float wx[4] = {cubic2(tx + 1.f), cubic1(tx), cubic1(1.f - tx), cubic2(2.f - tx)};
            float wy[4] = {cubic2(ty + 1.f), cubic1(ty), cubic1(1.f - ty), cubic2(2.f - ty)};
            float acc = 0.f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int yy = min(max(iy - 1 + j, 0), in_h - 1);
                float row = 0.f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int xx = min(max(ix - 1 + i, 0), in_w - 1);
                    row += wx[i] * L[yy * in_w + xx];
                }
                acc += wy[j] * row;
            }
            v = acc;
        }
    }
    bool fg = inside && v > 0.f;
    if (inside) out[(size_t)b * out_h * out_w + (size_t)y * out_w + x] = fg ? 1 : 0;
    // warp-aggregated area and bounding box
    unsigned m = __activemask();
    unsigned n = __reduce_add_sync(m, fg ? 1u : 0u);
    int mnx = __reduce_min_sync(m, fg ? x : 0x7fffffff);
    int mny = __reduce_min_sync(m, fg ? y : 0x7fffffff);
    int mxx = __reduce_max_sync(m, fg ? x : -1);
    int mxy = __reduce_max_sync(m, fg ? y : -1);
    int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
    if (lane == __ffs(m) - 1 && n) {
        int* s = stats + b * 8;
        atomicAdd(s + 0, (int)n);
        atomicMin(s + 1, mnx); atomicMin(s + 2, mny);
        atomicMax(s + 3, mxx); atomicMax(s + 4, mxy);
    }
}

// ------------------------------------------------------------------------------------------ connected components
__device__ __forceinline__ int cc_find(const int* L, int x) {
    int p = L[x];
    while (p != x) { x = p; p = L[x]; }
    return x;
}

__device__ void cc_union(int* L, int a, int b) {
    bool done = false;
    while (!done) {
        a = cc_find(L, a);
        b = cc_find(L, b);
        if (a < b) {
            int old = atomicMin(&L[b], a);
            done = (old == b);
            b = old;
        } else if (b < a) {
            int old = atomicMin(&L[a], b);
            done = (old == a);
            a = old;
        } else {
            done = true;
        }
    }
}

// labels: -1 for background, own index for foreground
__global__ void cc_init(const unsigned char* __restrict__ mask, int* __restrict__ L, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) L[i] = mask[i] ? i : -1;
}

// union every foreground pixel with its foreground neighbours to the left, up-left, up and up-right (8-connected)
__global__ void cc_merge(const unsigned char* __restrict__ mask, int* L, int h, int w) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int i = y * w + x;
    if (!mask[i]) return;
    if (x > 0 && mask[i - 1]) cc_union(L, i, i - 1);
    if (y > 0) {
        if (mask[i - w]) cc_union(L, i, i - w);
        if (x > 0 && mask[i - w - 1]) cc_union(L, i, i - w - 1);
        if (x < w - 1 && mask[i - w + 1]) cc_union(L, i, i - w + 1);
    }
}

// flatten every label to its root, count roots and accumulate the area of each component at its root
// out[0] = number of components, out[1] = area of the largest component (filled by cc_largest)
__global__ void cc_compress(int* L, int* __restrict__ area, int* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || L[i] < 0) return;
    int r = cc_find(L, i);
    L[i] = r;
    if (r == i) atomicAdd(out, 1);
    atomicAdd(area + r, 1);
}

__global__ void cc_largest(const int* __restrict__ L, const int* __restrict__ area, int* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int a = (i < n && L[i] == i) ? area[i] : 0;
    unsigned m = __activemask();
    a = __reduce_max_sync(m, a);
    if ((threadIdx.x & 31) == 0 && a) atomicMax(out + 1, a);
}

// reset the per-prompt stats and the CC scratch in one launch: stats {0, BIG, BIG, -1, -1, 0, 0, 0} x n_stats
__global__ void reset_stats(int* stats, int n_stats, int* area, int n_area) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_stats * 8) {
        int k = i & 7;
        stats[i] = (k == 1 || k == 2) ? 0x7fffffff : ((k == 3 || k == 4) ? -1 : 0);
    }
    if (i < n_area) area[i] = 0;
}

}  // extern "C"
