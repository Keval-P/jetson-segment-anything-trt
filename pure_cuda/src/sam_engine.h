// C API of the pure CUDA EfficientSAM engine (engine.cu). Every call is asynchronous on the engine's stream
// unless it returns data to the host (sam_sync, sam_get_*).
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct SamEngine SamEngine;

SamEngine* sam_create(const char* weights, int use_cublas);   // loads weights, allocates, captures the graphs
void sam_destroy(SamEngine* e);
int sam_dim(SamEngine* e);                                    // encoder width: 192 (ViT-Ti) or 384 (ViT-S)
size_t sam_device_bytes(SamEngine* e);                        // weights + preallocated buffers
void sam_set_graphs(SamEngine* e, int on);                    // 1: encoder / decoder as CUDA graphs (default)

int sam_set_image(SamEngine* e, const unsigned char* rgb, int h, int w);  // copy + pre-processing kernel
void sam_encode(SamEngine* e);
void sam_encode_blocks(SamEngine* e, int n);                  // eager, first n ViT blocks only (parity checks)
void sam_set_prompt(SamEngine* e, const float* coords, const float* labels, int n);  // 1024-frame coords, n <= 6
void sam_decode(SamEngine* e);
void sam_post(SamEngine* e);                                  // mask at the image size
void sam_cc(SamEngine* e);                                    // connected components of the mask
void sam_cc_stats(SamEngine* e, int* out2);                   // [count, largest area]
void sam_sync(SamEngine* e);
void sam_get_mask(SamEngine* e, unsigned char* out);          // h * w bytes, 0 / 1
float sam_get_score(SamEngine* e);
long sam_get_tensor(SamEngine* e, const char* name, float* out, long max_n);
long sam_set_tensor(SamEngine* e, const char* name, const float* in, long n);   // "embed" only

void sam_profile(SamEngine* e, int part, char* buf, int len);  // per-op times of an eager run
void sam_selftest(SamEngine* e, float* gemm_rel_err, float* attn_rel_err);
float sam_bench_gemm(SamEngine* e, int M, int N, int K, int use_cublas, int iters);

#ifdef __cplusplus
}
#endif
