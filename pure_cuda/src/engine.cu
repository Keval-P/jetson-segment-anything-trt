// EfficientSAM (ViT-Ti / ViT-S) in plain CUDA: image encoder, prompt encoder and mask decoder with hand-written
// kernels, FP16 tensor cores with FP32 accumulation, one CUDA stream, every buffer allocated once at start-up,
// the encoder and the decoder each captured as one CUDA graph. No TensorRT, no cuDNN, no PyTorch, no ONNX
// Runtime. cuBLAS is only compiled in for the GEMM ablation (-DSAM_CUBLAS_ABLATION=ON) and only called when
// asked for.
//
// Exposed as a C API (sam_engine.h) so the Python benchmark (../s7_pure_cuda.py) can drive it with ctypes and
// the C++ benchmark (sam_bench.cpp) without Python.
//
// Data path for one image and one prompt:
//   uint8 RGB (pinned host) -> one async copy -> preprocess kernel (resize, normalise, patchify to FP16)
//   -> encoder graph: patch-embed GEMM (+bias +position) -> 12 x [LN, QKV GEMM, flash attention, proj GEMM
//      (+residual), LN, fc1 GEMM (+GELU), fc2 GEMM (+residual)] -> neck (1x1 GEMM, LN, im2col + 3x3 GEMM, LN)
//      -> image embedding [64 x 64 x 256] stays on the GPU
//   -> decoder graph: prompt copy (pinned -> device, inside the graph), prompt encoder, two-way transformer
//      (2 layers + final attention), 2 transposed convs (GEMM + scatter epilogue, GroupNorm, GELU), IoU head,
//      best-of-3 choice on the GPU, hypernetwork MLP of the chosen mask only, mask product -> 256 x 256 logits
//   -> post kernel: bicubic upscale to the image size + threshold -> uint8 mask
// Residual streams (encoder tokens, decoder tokens and keys) are FP32; GEMM inputs are FP16.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "attention.cuh"
#include "common.cuh"
#include "gemm.cuh"
#include "kernels.cuh"
#include "sam_engine.h"
// connected components of the mask: the same kernels as the TensorRT pipeline of steps 4-6
#include "../../cuda/kernels.cu"

#ifdef SAM_CUBLAS_ABLATION
#include <cublas_v2.h>
#endif

namespace {

constexpr int NTOK = 4096, EMB = 256, MAX_SIDE = 1024, NPTS = 6, NQ = 11;

struct Tensor {
  void* p = nullptr;
  int dtype = 0;
  int shape[4] = {1, 1, 1, 1};
};

struct Block {
  const float *n1w, *n1b, *n2w, *n2b, *qkvb, *projb, *fc1b, *fc2b;
  const half *qkvw, *projw, *fc1w, *fc2w;
};

struct Attn {  // decoder attention; the f16 members are the image-side projections
  const float *qw, *qb, *kw, *kb, *vw, *vb, *ow, *ob;
  const half *kw16, *vw16, *ow16;
};

struct DecLayer {
  Attn sa, t2i, i2t;
  const float *n1w, *n1b, *n2w, *n2b, *n3w, *n3b, *n4w, *n4b;
  const float *fc1w, *fc1b, *fc2w, *fc2b;
  const half* kqw;
  const float* kqb;
  float *sa_qkv_w, *sa_qkv_b, *i2t_kv_w, *i2t_kv_b;   // packed copies: [q;k;v] of self-attention, [k;v] of i2t
};

}  // namespace

struct SamEngine {
  int D = 0, depth = 0, H = 0, MLP = 0, n_sm = 0;
  int use_cublas = 0, use_graphs = 1;
  cudaStream_t s = nullptr;
  void* wbuf = nullptr;
  size_t wbytes = 0, abytes = 0;
  std::map<std::string, Tensor> t;
  // weights
  const half *patch_w, *neck0_w, *neck2_w, *up0_w, *up1_w;
  const float *patch_b, *pos, *neck1_w, *neck1_b, *neck3_w, *neck3_b, *dense_pe;
  const float *up0_b, *up0_gn_w, *up0_gn_b, *up1_b, *normf_w, *normf_b;
  const float *iou_l0w, *iou_l0b, *iou_l1w, *iou_l1b, *iou_fcw, *iou_fcb;
  float *hyp_l0w, *hyp_l0b, *hyp_l1w, *hyp_l1b, *hyp_fcw, *hyp_fcb;  // packed [4][...]
  PromptWeights pw;
  std::vector<Block> blocks;
  DecLayer dl[2];
  Attn fin;
  // buffers
  unsigned char *img_host = nullptr, *img_dev = nullptr;
  float* prompt_host = nullptr;   // pinned: coords [6][2] then labels [6]
  float* prompt_dev = nullptr;
  DevParams* P = nullptr;
  DevParams* P_host = nullptr;
  half *x16, *ln16, *qkv16, *att16, *mlp16, *res16, *n016, *col16;
  float *resid, *n0, *n1, *embed;
  float *keys, *queries, *qpe, *sq, *sqkv, *skv, *so, *hbuf, *t1, *t2, *hyp, *iou, *u0, *u1, *logits;
  half *keys16, *kpe16, *kq16, *v16, *o16, *u016, *kq0, *v0;   // kq0 / v0: layer-0 projections, per image
  double* gn_acc;
  float* gn_ms;
  unsigned char* mask;
  int *cc_labels, *cc_area, *cc_out;
  float* cublas_tmp = nullptr;
  int h = 0, w = 0;
  // profiling (eager runs only): the time from one mark to the next is charged to the first mark's name
  bool prof = false;
  std::vector<std::pair<std::string, cudaEvent_t>> marks;
  void mark(const char* name) {
    if (!prof) return;
    cudaEvent_t ev;
    CK(cudaEventCreate(&ev));
    CK(cudaEventRecord(ev, s));
    marks.push_back({name, ev});
  }
  cudaGraphExec_t enc_graph = nullptr, dec_graph = nullptr;
#ifdef SAM_CUBLAS_ABLATION
  cublasHandle_t cublas = nullptr;
#endif

  template <class T>
  const T* get(const std::string& name, int dtype) {
    auto it = t.find(name);
    if (it == t.end()) { fprintf(stderr, "weight %s missing\n", name.c_str()); exit(1); }
    if (it->second.dtype != dtype) { fprintf(stderr, "weight %s has the wrong type\n", name.c_str()); exit(1); }
    return reinterpret_cast<const T*>(it->second.p);
  }
  const float* f(const std::string& n) { return get<float>(n, 0); }
  const half* h16(const std::string& n) { return get<half>(n, 1); }

  template <class T>
  T* alloc(size_t n) {
    void* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    abytes += n * sizeof(T);
    return reinterpret_cast<T*>(p);
  }

  void load(const char* path);
  void gemm(int epi, const half* A, const half* W, int M, int N, int K, const float* bias, half* o16, float* o32,
            const float* aux = nullptr, int p0 = 0, int p1 = 0);
  void ln(const float* x, const float* w, const float* b, int rows, int C, float eps, float* o32, half* o16,
          const float* pe = nullptr, half* o16pe = nullptr);
  void lin(const float* x, int ldx, const float* W, const float* b, const float* resid, float* y, int M, int N,
           int K, int act, const int* sel = nullptr, long strideW = 0, int xrow = 0, const float* x2 = nullptr,
           int n_x2 = 0);
  void add(const float* a, const float* b, float* o, int n);
  int fa_f16acc = 0;  // SAM_FA_F16ACC=1: FP16 accumulation inside the flash attention (ablation)
  int fa_warps = 8;   // flash attention: 8 warps = 128 queries per block (SAM_FA_WARPS=4 for 64)
  void flash(const half* q, const half* k, const half* v, half* o, int n, int heads, float scale_log2) {
    if (fa_f16acc) flash_attn_kernel<8, true><<<dim3(n / 128, heads), 256, 0, s>>>(q, k, v, o, n, heads, scale_log2);
    else if (fa_warps == 4) flash_attn_kernel<4><<<dim3(n / 64, heads), 128, 0, s>>>(q, k, v, o, n, heads, scale_log2);
    else flash_attn_kernel<8><<<dim3(n / 128, heads), 256, 0, s>>>(q, k, v, o, n, heads, scale_log2);
  }
  void preprocess();
  void encoder(int nblocks);
  void layer0_projections();
  void decoder();
  void post();
  void capture();
};

// ---------------------------------------------------------------------------------------------- weights
void SamEngine::load(const char* path) {
  FILE* fp = fopen(path, "rb");
  if (!fp) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
  fseek(fp, 0, SEEK_END);
  size_t size = ftell(fp);
  fseek(fp, 0, SEEK_SET);
  std::vector<char> host(size);
  if (fread(host.data(), 1, size, fp) != size) { fprintf(stderr, "short read %s\n", path); exit(1); }
  fclose(fp);
  const int32_t* hdr = reinterpret_cast<const int32_t*>(host.data());
  if (hdr[0] != 0x4D415345 || hdr[1] != 1) { fprintf(stderr, "%s is not an EfficientSAM weight file\n", path); exit(1); }
  D = hdr[2]; depth = hdr[3]; H = hdr[4]; MLP = hdr[5];
  int n = hdr[6];
  CK(cudaMalloc(&wbuf, size));
  CK(cudaMemcpy(wbuf, host.data(), size, cudaMemcpyHostToDevice));
  wbytes = size;
  for (int i = 0; i < n; ++i) {
    const char* e = host.data() + 256 + 96 * i;
    Tensor x;
    std::string name(e, strnlen(e, 64));
    memcpy(&x.dtype, e + 64, 4);
    memcpy(x.shape, e + 72, 16);
    int64_t off;
    memcpy(&off, e + 88, 8);
    x.p = static_cast<char*>(wbuf) + off;
    t[name] = x;
  }
  patch_w = h16("enc.patch.w"); patch_b = f("enc.patch.b"); pos = f("enc.pos");
  blocks.resize(depth);
  for (int i = 0; i < depth; ++i) {
    std::string p = "enc." + std::to_string(i) + ".";
    Block& b = blocks[i];
    b.n1w = f(p + "norm1.w"); b.n1b = f(p + "norm1.b"); b.n2w = f(p + "norm2.w"); b.n2b = f(p + "norm2.b");
    b.qkvw = h16(p + "qkv.w"); b.qkvb = f(p + "qkv.b"); b.projw = h16(p + "proj.w"); b.projb = f(p + "proj.b");
    b.fc1w = h16(p + "fc1.w"); b.fc1b = f(p + "fc1.b"); b.fc2w = h16(p + "fc2.w"); b.fc2b = f(p + "fc2.b");
  }
  neck0_w = h16("enc.neck0.w"); neck1_w = f("enc.neck1.w"); neck1_b = f("enc.neck1.b");
  neck2_w = h16("enc.neck2.w"); neck3_w = f("enc.neck3.w"); neck3_b = f("enc.neck3.b");
  pw.gauss = f("pe.gauss"); pw.invalid = f("pe.invalid_points"); pw.point = f("pe.point_embeddings");
  pw.tl = f("pe.bbox_top_left_embeddings"); pw.br = f("pe.bbox_bottom_right_embeddings");
  pw.out_tokens = f("dec.tokens");
  dense_pe = f("pe.dense");
  auto attn = [&](const std::string& p, bool k16, bool v16, bool o16) {
    Attn a{};
    a.qw = f(p + ".q_proj.w"); a.qb = f(p + ".q_proj.b");
    a.kb = f(p + ".k_proj.b"); a.vb = f(p + ".v_proj.b"); a.ob = f(p + ".out_proj.b");
    if (k16) a.kw16 = h16(p + ".k_proj.w"); else a.kw = f(p + ".k_proj.w");
    if (v16) a.vw16 = h16(p + ".v_proj.w"); else a.vw = f(p + ".v_proj.w");
    if (o16) a.ow16 = h16(p + ".out_proj.w"); else a.ow = f(p + ".out_proj.w");
    return a;
  };
  for (int l = 0; l < 2; ++l) {
    std::string p = "dec." + std::to_string(l) + ".";
    DecLayer& d = dl[l];
    d.sa = attn(p + "sa", false, false, false);
    d.t2i = attn(p + "t2i", false, true, false);
    d.i2t = attn(p + "i2t", false, false, true);
    d.n1w = f(p + "norm1.w"); d.n1b = f(p + "norm1.b"); d.n2w = f(p + "norm2.w"); d.n2b = f(p + "norm2.b");
    d.n3w = f(p + "norm3.w"); d.n3b = f(p + "norm3.b"); d.n4w = f(p + "norm4.w"); d.n4b = f(p + "norm4.b");
    d.fc1w = f(p + "mlp.fc1.w"); d.fc1b = f(p + "mlp.fc1.b"); d.fc2w = f(p + "mlp.fc2.w"); d.fc2b = f(p + "mlp.fc2.b");
    d.kqw = h16(p + "kq.w"); d.kqb = f(p + "kq.b");
    d.sa_qkv_w = alloc<float>(3 * 65536); d.sa_qkv_b = alloc<float>(768);
    d.i2t_kv_w = alloc<float>(2 * 32768); d.i2t_kv_b = alloc<float>(256);
    const float* src_w[5] = {d.sa.qw, d.sa.kw, d.sa.vw, d.i2t.kw, d.i2t.vw};
    const float* src_b[5] = {d.sa.qb, d.sa.kb, d.sa.vb, d.i2t.kb, d.i2t.vb};
    for (int j = 0; j < 3; ++j) {
      CK(cudaMemcpy(d.sa_qkv_w + j * 65536, src_w[j], 65536 * 4, cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(d.sa_qkv_b + j * 256, src_b[j], 256 * 4, cudaMemcpyDeviceToDevice));
    }
    for (int j = 0; j < 2; ++j) {
      CK(cudaMemcpy(d.i2t_kv_w + j * 32768, src_w[3 + j], 32768 * 4, cudaMemcpyDeviceToDevice));
      CK(cudaMemcpy(d.i2t_kv_b + j * 128, src_b[3 + j], 128 * 4, cudaMemcpyDeviceToDevice));
    }
  }
  fin = attn("dec.final", true, true, false);
  normf_w = f("dec.norm_final.w"); normf_b = f("dec.norm_final.b");
  up0_w = h16("dec.up0.w"); up0_b = f("dec.up0.b"); up0_gn_w = f("dec.up0.gn.w"); up0_gn_b = f("dec.up0.gn.b");
  up1_w = h16("dec.up1.w"); up1_b = f("dec.up1.b");
  iou_l0w = f("dec.iou.l0.w"); iou_l0b = f("dec.iou.l0.b"); iou_l1w = f("dec.iou.l1.w"); iou_l1b = f("dec.iou.l1.b");
  iou_fcw = f("dec.iou.fc.w"); iou_fcb = f("dec.iou.fc.b");
  // the four hypernetwork MLPs packed contiguously, so one kernel can pick the chosen one on the GPU
  hyp_l0w = alloc<float>(4 * 65536); hyp_l0b = alloc<float>(4 * 256);
  hyp_l1w = alloc<float>(4 * 65536); hyp_l1b = alloc<float>(4 * 256);
  hyp_fcw = alloc<float>(4 * 32 * 256); hyp_fcb = alloc<float>(4 * 32);
  for (int i = 0; i < 4; ++i) {
    std::string p = "dec.hyper" + std::to_string(i) + ".";
    CK(cudaMemcpy(hyp_l0w + i * 65536, f(p + "l0.w"), 65536 * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(hyp_l0b + i * 256, f(p + "l0.b"), 256 * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(hyp_l1w + i * 65536, f(p + "l1.w"), 65536 * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(hyp_l1b + i * 256, f(p + "l1.b"), 256 * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(hyp_fcw + i * 8192, f(p + "fc.w"), 8192 * 4, cudaMemcpyDeviceToDevice));
    CK(cudaMemcpy(hyp_fcb + i * 32, f(p + "fc.b"), 32 * 4, cudaMemcpyDeviceToDevice));
  }
}

// ---------------------------------------------------------------------------------------------- launchers
void SamEngine::gemm(int epi, const half* A, const half* W, int M, int N, int K, const float* bias, half* o16,
                     float* o32, const float* aux, int p0, int p1) {
  GemmArgs g{A, W, M, N, K, bias, o16, o32, aux, p0, p1};
#ifdef SAM_CUBLAS_ABLATION
  if (use_cublas) {
    // C^T (col-major [N, M]) = W (as col-major [K, N], transposed) x A^T (col-major [K, M])
    const float one = 1.f, zero = 0.f;
    if (cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero,
                     cublas_tmp, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT) != CUBLAS_STATUS_SUCCESS) {
      fprintf(stderr, "cublasGemmEx failed\n");
      exit(1);
    }
    launch_epilogue(epi, g, cublas_tmp, s);
    return;
  }
#endif
  launch_gemm(epi, g, s, n_sm);
}

void SamEngine::ln(const float* x, const float* w, const float* b, int rows, int C, float eps, float* o32, half* o16,
                   const float* pe, half* o16pe) {
  layernorm_kernel<<<(rows + 7) / 8, 256, 0, s>>>(x, w, b, rows, C, eps, o32, o16, pe, o16pe);
}

void SamEngine::lin(const float* x, int ldx, const float* W, const float* b, const float* resid, float* y, int M,
                    int N, int K, int act, const int* sel, long strideW, int xrow, const float* x2, int n_x2) {
  if (K % 128 || ldx % 4) { fprintf(stderr, "small linear: K = %d not a multiple of 128\n", K); exit(1); }
  small_linear_kernel<<<(N + 7) / 8, 256, 0, s>>>(x, x2, n_x2, ldx, W, b, resid, y, M, N, K, act, sel, strideW,
                                                  xrow);
}

void SamEngine::add(const float* a, const float* b, float* o, int n) {
  add_kernel<<<(n + 255) / 256, 256, 0, s>>>(a, b, o, n);
}

// ---------------------------------------------------------------------------------------------- forward
void SamEngine::preprocess() {
  preprocess_patches_kernel<<<dim3(1024 / 32, 1024 / 8), dim3(32, 8), 0, s>>>(img_dev, P, x16);
}

__global__ void f32_to_f16_kernel(const float* __restrict__ x, half* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __float2half(x[i]);
}

void SamEngine::encoder(int nblocks) {
  const float scale_log2 = 0.125f * 1.4426950408889634f;   // 1/sqrt(64) * log2(e)
  mark("enc.patch_embed_gemm");
  gemm(EPI_F32, x16, patch_w, NTOK, D, 768, patch_b, nullptr, resid, pos);
  for (int i = 0; i < nblocks; ++i) {
    const Block& b = blocks[i];
    mark("enc.layernorm");
    ln(resid, b.n1w, b.n1b, NTOK, D, 1e-6f, nullptr, ln16);
    mark("enc.qkv_gemm");
    gemm(EPI_QKV, ln16, b.qkvw, NTOK, 3 * D, D, b.qkvb, qkv16, nullptr, nullptr, H, D);
    size_t hs = (size_t)H * NTOK * 64;
    mark("enc.flash_attention");
    flash(qkv16, qkv16 + hs, qkv16 + 2 * hs, att16, NTOK, H, scale_log2);
    mark("enc.proj_gemm_residual");
    gemm(EPI_RESID_F32, att16, b.projw, NTOK, D, D, b.projb, nullptr, resid);
    mark("enc.layernorm");
    ln(resid, b.n2w, b.n2b, NTOK, D, 1e-6f, nullptr, ln16);
    mark("enc.fc1_gemm_gelu");
    gemm(EPI_F16_GELU, ln16, b.fc1w, NTOK, MLP, D, b.fc1b, mlp16, nullptr);
    mark("enc.fc2_gemm_residual");
    gemm(EPI_RESID_F32, mlp16, b.fc2w, NTOK, D, MLP, b.fc2b, nullptr, resid);
  }
  if (nblocks < depth) { mark("end"); return; }
  mark("enc.neck");
  // neck: 1x1 conv, LayerNorm2d, 3x3 conv, LayerNorm2d (token-major, so LayerNorm2d is a per-token LayerNorm)
  f32_to_f16_kernel<<<(NTOK * D + 255) / 256, 256, 0, s>>>(resid, res16, NTOK * D);
  gemm(EPI_F32, res16, neck0_w, NTOK, EMB, D, nullptr, nullptr, n0);
  ln(n0, neck1_w, neck1_b, NTOK, EMB, 1e-6f, nullptr, n016);
  im2col3x3_kernel<<<(NTOK * 9 * 32 + 255) / 256, 256, 0, s>>>(n016, col16);
  gemm(EPI_F32, col16, neck2_w, NTOK, EMB, 9 * EMB, nullptr, nullptr, n1);
  ln(n1, neck3_w, neck3_b, NTOK, EMB, 1e-6f, embed, nullptr);
  // The decoder's first layer projects the image embedding (k of tokens->image, q of image->tokens, v of
  // tokens->image) before anything depends on the prompt: done once per image here, not once per click.
  mark("enc.decoder_layer0_projections");
  layer0_projections();
  mark("end");
}

void SamEngine::layer0_projections() {
  keys_init_kernel<<<(NTOK * EMB + 255) / 256, 256, 0, s>>>(embed, dense_pe, nullptr, keys16, kpe16, NTOK * EMB);
  gemm(EPI_F16, kpe16, dl[0].kqw, NTOK, EMB, EMB, dl[0].kqb, kq0, nullptr);
  gemm(EPI_F16, keys16, dl[0].t2i.vw16, NTOK, EMB / 2, EMB, dl[0].t2i.vb, v0, nullptr);
}

void SamEngine::decoder() {
  const int C = EMB, CI = EMB / 2;   // token width, internal width of the cross attentions
  mark("dec.prompt_encoder");
  CK(cudaMemcpyAsync(prompt_dev, prompt_host, NPTS * 3 * sizeof(float), cudaMemcpyHostToDevice, s));
  prompt_encode_kernel<<<NQ, 256, 0, s>>>(prompt_dev, prompt_dev + 2 * NPTS, NPTS, pw, queries, qpe);
  for (int l = 0; l < 2; ++l) {
    const DecLayer& d = dl[l];
    // self-attention of the tokens (EfficientSAM adds the PE to the residual stream from layer 1 on)
    mark("dec.token_side");
    if (l > 0) add(queries, qpe, queries, NQ * C);
    lin(queries, C, d.sa_qkv_w, d.sa_qkv_b, nullptr, sqkv, NQ, 3 * C, C, 0);   // [q | k | v] per token row
    attn_tokens_kernel<<<(NQ * C + 255) / 256, 256, 0, s>>>(sqkv, sqkv + C, sqkv + 2 * C, 3 * C, so, NQ, C, 8);
    lin(so, C, d.sa.ow, d.sa.ob, queries, queries, NQ, C, C, 0);
    ln(queries, d.n1w, d.n1b, NQ, C, 1e-5f, queries, nullptr);
    // tokens -> image
    lin(queries, C, d.t2i.qw, d.t2i.qb, nullptr, sq, NQ, CI, C, 0, nullptr, 0, 0, qpe, CI);
    mark("dec.image_side_gemms");
    half* kq = l == 0 ? kq0 : kq16;   // [k of t2i | q of i2t], layer 0 precomputed per image
    half* vv = l == 0 ? v0 : v16;
    if (l > 0) {
      gemm(EPI_F16, kpe16, d.kqw, NTOK, 2 * CI, C, d.kqb, kq16, nullptr);
      gemm(EPI_F16, keys16, d.t2i.vw16, NTOK, CI, C, d.t2i.vb, v16, nullptr);
    }
    mark("dec.attn_tokens_to_image");
    attn_tok2img_kernel<<<dim3(NQ, 8), 256, 0, s>>>(sq, kq, 2 * CI, vv, CI, so, NTOK, 8, 0.25f);
    mark("dec.token_side");
    lin(so, CI, d.t2i.ow, d.t2i.ob, queries, queries, NQ, C, CI, 0);
    ln(queries, d.n2w, d.n2b, NQ, C, 1e-5f, queries, nullptr);
    // MLP
    lin(queries, C, d.fc1w, d.fc1b, nullptr, hbuf, NQ, 2048, C, 1);
    lin(hbuf, 2048, d.fc2w, d.fc2b, queries, queries, NQ, C, 2048, 0);
    ln(queries, d.n3w, d.n3b, NQ, C, 1e-5f, queries, nullptr);
    // image -> tokens
    lin(queries, C, d.i2t_kv_w, d.i2t_kv_b, nullptr, skv, NQ, 2 * CI, C, 0, nullptr, 0, 0, qpe, CI);  // [k | v]
    mark("dec.attn_image_to_tokens");
    attn_img2tok_kernel<<<(NTOK * 8 + 255) / 256, 256, 0, s>>>(kq + CI, 2 * CI, skv, skv + CI, 2 * CI, o16, NTOK, NQ,
                                                               8, 0.25f);
    mark("dec.image_side_gemms");
    if (l == 0)   // keys = image embedding + attention output (the embedding itself stays untouched)
      gemm(EPI_F32, o16, d.i2t.ow16, NTOK, C, CI, d.i2t.ob, nullptr, keys, embed);
    else
      gemm(EPI_RESID_F32, o16, d.i2t.ow16, NTOK, C, CI, d.i2t.ob, nullptr, keys);
    mark("dec.layernorm_keys");
    ln(keys, d.n4w, d.n4b, NTOK, C, 1e-5f, keys, keys16, dense_pe, kpe16);
  }
  // final attention tokens -> image
  mark("dec.final_attention");
  lin(queries, C, fin.qw, fin.qb, nullptr, sq, NQ, CI, C, 0, nullptr, 0, 0, qpe, CI);
  gemm(EPI_F16, kpe16, fin.kw16, NTOK, CI, C, fin.kb, kq16, nullptr);
  gemm(EPI_F16, keys16, fin.vw16, NTOK, CI, C, fin.vb, v16, nullptr);
  attn_tok2img_kernel<<<dim3(NQ, 8), 256, 0, s>>>(sq, kq16, CI, v16, CI, so, NTOK, 8, 0.25f);
  lin(so, CI, fin.ow, fin.ob, queries, queries, NQ, C, CI, 0);
  ln(queries, normf_w, normf_b, NQ, C, 1e-5f, queries, nullptr);
  // upscaling: ConvT 256->64 (x2), GroupNorm(1), GELU, ConvT 64->32 (x2), GELU
  mark("dec.upscale_convT1");
  gemm(EPI_CONVT_F32, keys16, up0_w, NTOK, 4 * 64, C, up0_b, nullptr, u0, nullptr, 64, 64);
  mark("dec.groupnorm_gelu");
  CK(cudaMemsetAsync(gn_acc, 0, 2 * sizeof(double), s));
  const int n_u0 = 128 * 128 * 64;
  sum_sq_kernel<<<4 * n_sm, 256, 0, s>>>(u0, n_u0, gn_acc);
  groupnorm_stats_kernel<<<1, 1, 0, s>>>(gn_acc, gn_ms, n_u0, 1e-5f);
  groupnorm_gelu_kernel<<<(n_u0 / 4 + 255) / 256, 256, 0, s>>>(u0, gn_ms, up0_gn_w, up0_gn_b, u016, n_u0, 64);
  mark("dec.upscale_convT2");
  gemm(EPI_CONVT_GELU_F32, u016, up1_w, 128 * 128, 4 * 32, 64, up1_b, nullptr, u1, nullptr, 32, 128);
  // IoU head on token 0, best of masks 1..3, hypernetwork MLP of that mask only, mask product
  mark("dec.iou_and_hyper_heads");
  lin(queries, C, iou_l0w, iou_l0b, nullptr, t1, 1, C, C, 1);
  lin(t1, C, iou_l1w, iou_l1b, nullptr, t2, 1, C, C, 1);
  lin(t2, C, iou_fcw, iou_fcb, nullptr, iou, 1, 4, C, 0);
  select_best_kernel<<<1, 1, 0, s>>>(iou, P);
  const int* sel = &P->best;   // mask index m = best + 1: hypernetwork m reads token 1 + m
  lin(queries + 2 * C, C, hyp_l0w + 65536, hyp_l0b + 256, nullptr, t1, 1, C, C, 1, sel, 65536, 1);
  lin(t1, C, hyp_l1w + 65536, hyp_l1b + 256, nullptr, t2, 1, C, C, 1, sel, 65536, 0);
  lin(t2, C, hyp_fcw + 8192, hyp_fcb + 32, nullptr, hyp, 1, 32, C, 0, sel, 8192, 0);
  mark("dec.mask_product");
  mask_product_kernel<<<256, 256, 0, s>>>(hyp, u1, logits, 65536);
  mark("end");
}

void SamEngine::post() {
  upsample_mask_kernel<<<dim3(MAX_SIDE / 32, MAX_SIDE / 8), dim3(32, 8), 0, s>>>(logits, P, mask);
}

void SamEngine::capture() {
  // one eager run first: sets the kernels' shared-memory attributes and checks that everything launches
  encoder(depth);
  decoder();
  CK(cudaStreamSynchronize(s));
  CK(cudaGetLastError());
  cudaGraph_t g;
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  encoder(depth);
  CK(cudaStreamEndCapture(s, &g));
  CK(cudaGraphInstantiate(&enc_graph, g, 0));
  CK(cudaGraphDestroy(g));
  CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
  decoder();
  CK(cudaStreamEndCapture(s, &g));
  CK(cudaGraphInstantiate(&dec_graph, g, 0));
  CK(cudaGraphDestroy(g));
}

// ---------------------------------------------------------------------------------------------- C API
extern "C" {

SamEngine* sam_create(const char* weights, int use_cublas) {
  SamEngine* e = new SamEngine();
  cudaDeviceProp prop;
  CK(cudaGetDeviceProperties(&prop, 0));
  e->n_sm = prop.multiProcessorCount;
  if (const char* fw = getenv("SAM_FA_WARPS")) e->fa_warps = atoi(fw);
  if (const char* fa = getenv("SAM_FA_F16ACC")) e->fa_f16acc = atoi(fa);
  CK(cudaStreamCreateWithFlags(&e->s, cudaStreamNonBlocking));
  e->load(weights);
#ifdef SAM_CUBLAS_ABLATION
  e->use_cublas = use_cublas;
  if (use_cublas) {
    cublasCreate(&e->cublas);
    cublasSetStream(e->cublas, e->s);
    e->cublas_tmp = e->alloc<float>((size_t)NTOK * std::max(4 * e->MLP, 2304));
  }
#else
  if (use_cublas) { fprintf(stderr, "built without SAM_CUBLAS_ABLATION\n"); exit(1); }
#endif
  const int D = e->D;
  CK(cudaHostAlloc(&e->img_host, MAX_SIDE * MAX_SIDE * 3, cudaHostAllocDefault));
  CK(cudaHostAlloc(&e->prompt_host, NPTS * 3 * sizeof(float), cudaHostAllocDefault));
  CK(cudaHostAlloc(&e->P_host, sizeof(DevParams), cudaHostAllocDefault));
  memset(e->prompt_host, 0, NPTS * 3 * sizeof(float));
  e->img_dev = e->alloc<unsigned char>(MAX_SIDE * MAX_SIDE * 3);
  e->prompt_dev = e->alloc<float>(NPTS * 3);
  e->P = e->alloc<DevParams>(1);
  e->x16 = e->alloc<half>((size_t)NTOK * 768);
  e->resid = e->alloc<float>((size_t)NTOK * D);
  e->ln16 = e->alloc<half>((size_t)NTOK * D);
  e->res16 = e->alloc<half>((size_t)NTOK * D);
  e->qkv16 = e->alloc<half>((size_t)NTOK * 3 * D);
  e->att16 = e->alloc<half>((size_t)NTOK * D);
  e->mlp16 = e->alloc<half>((size_t)NTOK * e->MLP);
  e->n0 = e->alloc<float>((size_t)NTOK * EMB);
  e->n016 = e->alloc<half>((size_t)NTOK * EMB);
  e->col16 = e->alloc<half>((size_t)NTOK * 9 * EMB);
  e->n1 = e->alloc<float>((size_t)NTOK * EMB);
  e->embed = e->alloc<float>((size_t)NTOK * EMB);
  e->keys = e->alloc<float>((size_t)NTOK * EMB);
  e->keys16 = e->alloc<half>((size_t)NTOK * EMB);
  e->kpe16 = e->alloc<half>((size_t)NTOK * EMB);
  e->kq16 = e->alloc<half>((size_t)NTOK * EMB);
  e->v16 = e->alloc<half>((size_t)NTOK * EMB / 2);
  e->o16 = e->alloc<half>((size_t)NTOK * EMB / 2);
  e->kq0 = e->alloc<half>((size_t)NTOK * EMB);
  e->v0 = e->alloc<half>((size_t)NTOK * EMB / 2);
  for (float** p : {&e->queries, &e->qpe, &e->sq, &e->so}) *p = e->alloc<float>(16 * EMB);
  e->sqkv = e->alloc<float>(16 * 3 * EMB);
  e->skv = e->alloc<float>(16 * EMB);
  e->hbuf = e->alloc<float>(16 * 2048);
  e->t1 = e->alloc<float>(EMB);
  e->t2 = e->alloc<float>(EMB);
  e->hyp = e->alloc<float>(32);
  e->iou = e->alloc<float>(4);
  e->u0 = e->alloc<float>(128 * 128 * 64);
  e->u016 = e->alloc<half>(128 * 128 * 64);
  e->u1 = e->alloc<float>(256 * 256 * 32);
  e->logits = e->alloc<float>(256 * 256);
  e->gn_acc = e->alloc<double>(2);
  e->gn_ms = e->alloc<float>(2);
  e->mask = e->alloc<unsigned char>(MAX_SIDE * MAX_SIDE);
  e->cc_labels = e->alloc<int>(MAX_SIDE * MAX_SIDE);
  e->cc_area = e->alloc<int>(MAX_SIDE * MAX_SIDE);
  e->cc_out = e->alloc<int>(8);
  CK(cudaMemset(e->x16, 0, (size_t)NTOK * 768 * 2));
  CK(cudaMemset(e->P, 0, sizeof(DevParams)));
  e->capture();
  return e;
}

void sam_destroy(SamEngine* e) {
  if (!e) return;
  cudaStreamSynchronize(e->s);
  if (e->enc_graph) cudaGraphExecDestroy(e->enc_graph);
  if (e->dec_graph) cudaGraphExecDestroy(e->dec_graph);
  // device buffers are released with the context at process exit; the engine lives as long as the process
  delete e;
}

int sam_dim(SamEngine* e) { return e->D; }
size_t sam_device_bytes(SamEngine* e) { return e->wbytes + e->abytes; }
void sam_set_graphs(SamEngine* e, int on) { e->use_graphs = on; }

int sam_set_image(SamEngine* e, const unsigned char* img, int h, int w) {
  if (h > MAX_SIDE || w > MAX_SIDE || h < 1 || w < 1) return -1;
  CK(cudaStreamSynchronize(e->s));   // the pinned staging buffer may still be read by a previous copy
  memcpy(e->img_host, img, (size_t)h * w * 3);
  e->P_host->src_h = h;
  e->P_host->src_w = w;
  e->h = h;
  e->w = w;
  CK(cudaMemcpyAsync(e->img_dev, e->img_host, (size_t)h * w * 3, cudaMemcpyHostToDevice, e->s));
  CK(cudaMemcpyAsync(e->P, e->P_host, 2 * sizeof(int), cudaMemcpyHostToDevice, e->s));
  e->preprocess();
  return 0;
}

void sam_encode(SamEngine* e) {
  if (e->use_graphs) CK(cudaGraphLaunch(e->enc_graph, e->s));
  else e->encoder(e->depth);
}

// Runs the encoder eagerly up to (not including) block n; the token stream is then readable as "resid".
void sam_encode_blocks(SamEngine* e, int n) { e->encoder(std::min(n, e->depth)); }

// coords [n][2] in the 1024 x 1024 frame and labels [n] (n <= 6), padded here to 6 points with label -1.
void sam_set_prompt(SamEngine* e, const float* coords, const float* labels, int n) {
  CK(cudaStreamSynchronize(e->s));
  for (int i = 0; i < NPTS; ++i) {
    bool v = i < n;
    e->prompt_host[2 * i] = v ? coords[2 * i] : -1.f;
    e->prompt_host[2 * i + 1] = v ? coords[2 * i + 1] : -1.f;
    e->prompt_host[2 * NPTS + i] = v ? labels[i] : -1.f;
  }
}

void sam_decode(SamEngine* e) {
  if (e->use_graphs) CK(cudaGraphLaunch(e->dec_graph, e->s));
  else e->decoder();
}

void sam_post(SamEngine* e) { e->post(); }

// 8-connected components of the current mask: number of components and area of the largest one.
void sam_cc(SamEngine* e) {
  const int n = e->h * e->w, g = (n + 255) / 256;
  reset_stats<<<g, 256, 0, e->s>>>(e->cc_out, 1, e->cc_area, n);
  cc_init<<<g, 256, 0, e->s>>>(e->mask, e->cc_labels, n);
  cc_merge<<<dim3((e->w + 31) / 32, (e->h + 7) / 8), dim3(32, 8), 0, e->s>>>(e->mask, e->cc_labels, e->h, e->w);
  cc_compress<<<g, 256, 0, e->s>>>(e->cc_labels, e->cc_area, e->cc_out + 5, n);
  cc_largest<<<g, 256, 0, e->s>>>(e->cc_labels, e->cc_area, e->cc_out + 5, n);
}

void sam_cc_stats(SamEngine* e, int* out2) {
  CK(cudaMemcpyAsync(out2, e->cc_out + 5, 2 * sizeof(int), cudaMemcpyDeviceToHost, e->s));
  CK(cudaStreamSynchronize(e->s));
}

void sam_sync(SamEngine* e) {
  CK(cudaStreamSynchronize(e->s));
  CK(cudaGetLastError());
}

void sam_get_mask(SamEngine* e, unsigned char* out) {
  CK(cudaMemcpyAsync(out, e->mask, (size_t)e->h * e->w, cudaMemcpyDeviceToHost, e->s));
  CK(cudaStreamSynchronize(e->s));
}

float sam_get_score(SamEngine* e) {
  DevParams p;
  CK(cudaMemcpyAsync(&p, e->P, sizeof(p), cudaMemcpyDeviceToHost, e->s));
  CK(cudaStreamSynchronize(e->s));
  return p.score;
}

// Copies an internal FP32 tensor to the host (parity checks): returns its element count, or -1.
long sam_get_tensor(SamEngine* e, const char* name, float* out, long max_n) {
  std::string n(name);
  const float* p = nullptr;
  long cnt = 0;
  if (n == "resid") { p = e->resid; cnt = (long)NTOK * e->D; }
  else if (n == "embed") { p = e->embed; cnt = (long)NTOK * EMB; }
  else if (n == "keys") { p = e->keys; cnt = (long)NTOK * EMB; }
  else if (n == "queries") { p = e->queries; cnt = NQ * EMB; }
  else if (n == "iou") { p = e->iou; cnt = 4; }
  else if (n == "u1") { p = e->u1; cnt = 256L * 256 * 32; }
  else if (n == "logits") { p = e->logits; cnt = 256 * 256; }
  else return -1;
  if (out) {
    CK(cudaMemcpyAsync(out, p, std::min(cnt, max_n) * sizeof(float), cudaMemcpyDeviceToHost, e->s));
    CK(cudaStreamSynchronize(e->s));
  }
  return cnt;
}

// Runs the encoder (part 0) or the decoder (part 1) eagerly with an event between ops and writes
// "name ms\n" lines, summed per op name, into buf.
void sam_profile(SamEngine* e, int part, char* buf, int len) {
  CK(cudaStreamSynchronize(e->s));
  e->prof = true;
  e->marks.clear();
  if (part == 0) e->encoder(e->depth); else e->decoder();
  CK(cudaStreamSynchronize(e->s));
  e->prof = false;
  std::vector<std::pair<std::string, float>> acc;
  for (size_t i = 0; i + 1 < e->marks.size(); ++i) {
    float ms;
    CK(cudaEventElapsedTime(&ms, e->marks[i].second, e->marks[i + 1].second));
    auto it = std::find_if(acc.begin(), acc.end(), [&](auto& p) { return p.first == e->marks[i].first; });
    if (it == acc.end()) acc.push_back({e->marks[i].first, ms}); else it->second += ms;
  }
  for (auto& m : e->marks) cudaEventDestroy(m.second);
  e->marks.clear();
  std::string out;
  for (auto& p : acc) out += p.first + " " + std::to_string(p.second) + "\n";
  snprintf(buf, len, "%s", out.c_str());
}

// Overwrites the image embedding with one computed elsewhere (to check the decoder on its own).
long sam_set_tensor(SamEngine* e, const char* name, const float* in, long n) {
  if (std::string(name) != "embed" || n != (long)NTOK * EMB) return -1;
  CK(cudaMemcpyAsync(e->embed, in, n * sizeof(float), cudaMemcpyHostToDevice, e->s));
  e->layer0_projections();
  CK(cudaStreamSynchronize(e->s));
  return n;
}

// Checks the GEMM (every epilogue path used here goes through the same main loop) and the flash attention
// kernel against simple reference kernels on random data. Returns the max relative errors.
__global__ void ref_gemm_kernel(const half* A, const half* W, float* C, int M, int N, int K) {
  int n = blockIdx.x * blockDim.x + threadIdx.x, m = blockIdx.y;
  if (n >= N) return;
  float a = 0.f;
  for (int k = 0; k < K; ++k) a += __half2float(A[(size_t)m * K + k]) * __half2float(W[(size_t)n * K + k]);
  C[(size_t)m * N + n] = a;
}
__global__ void rand_half_kernel(half* x, size_t n, unsigned seed, float scale) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned h = (unsigned)i * 2654435761u ^ seed;
  h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
  x[i] = __float2half(((h & 0xffff) / 65535.f - 0.5f) * 2.f * scale);
}

void sam_selftest(SamEngine* e, float* gemm_err, float* attn_err) {
  cudaStream_t s = e->s;
  const int M = 4096, N = 576, K = 192;
  half *A, *W;
  float *C1, *C2;
  CK(cudaMalloc(&A, (size_t)M * K * 2)); CK(cudaMalloc(&W, (size_t)N * K * 2));
  CK(cudaMalloc(&C1, (size_t)M * N * 4)); CK(cudaMalloc(&C2, (size_t)M * N * 4));
  rand_half_kernel<<<(M * K + 255) / 256, 256, 0, s>>>(A, (size_t)M * K, 1, 1.f);
  rand_half_kernel<<<(N * K + 255) / 256, 256, 0, s>>>(W, (size_t)N * K, 2, 1.f);
  GemmArgs g{A, W, M, N, K, nullptr, nullptr, C1, nullptr, 0, 0};
  launch_gemm(EPI_F32, g, s, e->n_sm);
  ref_gemm_kernel<<<dim3((N + 127) / 128, M), 128, 0, s>>>(A, W, C2, M, N, K);
  std::vector<float> h1((size_t)M * N), h2((size_t)M * N);
  CK(cudaMemcpyAsync(h1.data(), C1, h1.size() * 4, cudaMemcpyDeviceToHost, s));
  CK(cudaMemcpyAsync(h2.data(), C2, h2.size() * 4, cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
  float mx = 0.f, ref = 0.f;
  for (size_t i = 0; i < h1.size(); ++i) { mx = std::max(mx, fabsf(h1[i] - h2[i])); ref = std::max(ref, fabsf(h2[i])); }
  *gemm_err = mx / ref;
  // attention: H = 2 heads of 4096 tokens
  const int Hh = 2;
  size_t n = (size_t)Hh * M * 64;
  half *q, *o1, *o2;
  float* S;
  CK(cudaMalloc(&q, 3 * n * 2)); CK(cudaMalloc(&o1, n * 2)); CK(cudaMalloc(&o2, n * 2));
  CK(cudaMalloc(&S, (size_t)Hh * M * M * 4));
  rand_half_kernel<<<(3 * n + 255) / 256, 256, 0, s>>>(q, 3 * n, 3, 2.f);
  e->flash(q, q + n, q + 2 * n, o1, M, Hh, 0.125f * 1.4426950408889634f);
  naive_attn_kernel<<<dim3(M / 128, Hh), 128, 0, s>>>(q, q + n, q + 2 * n, o2, S, M, Hh, 0.125f);
  std::vector<half> a1(n), a2(n);
  CK(cudaMemcpyAsync(a1.data(), o1, n * 2, cudaMemcpyDeviceToHost, s));
  CK(cudaMemcpyAsync(a2.data(), o2, n * 2, cudaMemcpyDeviceToHost, s));
  CK(cudaStreamSynchronize(s));
  mx = 0.f; ref = 0.f;
  for (size_t i = 0; i < n; ++i) {
    float x = __half2float(a1[i]), y = __half2float(a2[i]);
    mx = std::max(mx, fabsf(x - y)); ref = std::max(ref, fabsf(y));
  }
  *attn_err = mx / ref;
  cudaFree(A); cudaFree(W); cudaFree(C1); cudaFree(C2); cudaFree(q); cudaFree(o1); cudaFree(o2); cudaFree(S);
}

// One GEMM shape (FP16 output, no bias) timed with the engine's kernel (use_cublas 0) or, in the ablation build,
// cuBLAS + the engine's epilogue as a separate kernel (1, what the engine runs with --cublas) or cuBLAS writing
// FP16 directly (2, the GEMM alone). Returns microseconds per call (median of `iters` CUDA-event timings).
float sam_bench_gemm(SamEngine* e, int M, int N, int K, int use_cublas, int iters) {
  half *A, *W;
  float* C;
  CK(cudaMalloc(&A, (size_t)M * K * 2)); CK(cudaMalloc(&W, (size_t)N * K * 2)); CK(cudaMalloc(&C, (size_t)M * N * 4));
  rand_half_kernel<<<(M * K + 255) / 256, 256, 0, e->s>>>(A, (size_t)M * K, 1, 1.f);
  rand_half_kernel<<<(N * K + 255) / 256, 256, 0, e->s>>>(W, (size_t)N * K, 2, 1.f);
  int saved = e->use_cublas;
  float* saved_tmp = e->cublas_tmp;
  e->use_cublas = use_cublas == 1;
  if (use_cublas && !e->cublas_tmp) { fprintf(stderr, "engine created without cuBLAS\n"); exit(1); }
  cudaEvent_t a, b;
  cudaEventCreate(&a); cudaEventCreate(&b);
  std::vector<float> t;
  for (int i = 0; i < iters + 3; ++i) {
    cudaEventRecord(a, e->s);
#ifdef SAM_CUBLAS_ABLATION
    if (use_cublas == 2) {   // cuBLAS writing FP16 itself: the GEMM alone, no epilogue kernel
      const float one = 1.f, zero = 0.f;
      cublasGemmEx(e->cublas, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &one, W, CUDA_R_16F, K, A, CUDA_R_16F, K, &zero, C,
                   CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
    } else
#endif
    e->gemm(EPI_F16, A, W, M, N, K, nullptr, reinterpret_cast<half*>(C), nullptr);
    cudaEventRecord(b, e->s);
    cudaEventSynchronize(b);
    float ms;
    cudaEventElapsedTime(&ms, a, b);
    if (i >= 3) t.push_back(ms * 1000.f);
  }
  e->use_cublas = saved;
  e->cublas_tmp = saved_tmp;
  cudaFree(A); cudaFree(W); cudaFree(C);
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

}  // extern "C"
