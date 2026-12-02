// Stand-alone benchmark of the pure CUDA engine, no Python: one image (raw RGB file or a synthetic one) and one
// box prompt, timed per phase with a stream sync after each (the same protocol as the Python steps), plus the
// self-test of the GEMM and attention kernels and the GEMM ablation against cuBLAS.
//
//   sam_bench --weights esam_ti.bin [--image img.rgb --h 480 --w 640] [--iters 50] [--graphs 1] [--cublas 0]
//             [--selftest] [--gemm-bench] [--profile]
// Prints one JSON line.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "sam_engine.h"

static double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char** argv) {
  std::string weights, image;
  int h = 480, w = 640, iters = 50, graphs = 1, cublas = 0, selftest = 0, gemm_bench = 0, profile = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (a == "--weights") weights = next();
    else if (a == "--image") image = next();
    else if (a == "--h") h = std::stoi(next());
    else if (a == "--w") w = std::stoi(next());
    else if (a == "--iters") iters = std::stoi(next());
    else if (a == "--graphs") graphs = std::stoi(next());
    else if (a == "--cublas") cublas = std::stoi(next());
    else if (a == "--selftest") selftest = 1;
    else if (a == "--gemm-bench") gemm_bench = 1;
    else if (a == "--profile") profile = 1;
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
  }
  if (weights.empty()) { fprintf(stderr, "--weights is required\n"); return 1; }
  std::vector<unsigned char> img((size_t)h * w * 3);
  if (!image.empty()) {
    FILE* f = fopen(image.c_str(), "rb");
    if (!f || fread(img.data(), 1, img.size(), f) != img.size()) { fprintf(stderr, "cannot read %s\n", image.c_str()); return 1; }
    fclose(f);
  } else {
    for (int y = 0; y < h; ++y)
      for (int x = 0; x < w; ++x) {
        unsigned char* p = &img[((size_t)y * w + x) * 3];
        p[0] = (unsigned char)(x * 255 / w); p[1] = (unsigned char)(y * 255 / h); p[2] = (unsigned char)((x ^ y) & 255);
      }
  }
  cudaFree(nullptr);
  size_t free0, total;
  cudaMemGetInfo(&free0, &total);
  SamEngine* e = sam_create(weights.c_str(), cublas);
  sam_set_graphs(e, graphs);
  size_t free1;
  cudaMemGetInfo(&free1, &total);
  printf("{\"dim\": %d, \"graphs\": %d, \"cublas\": %d", sam_dim(e), graphs, cublas);
  if (selftest) {
    float ge, ae;
    sam_selftest(e, &ge, &ae);
    printf(", \"selftest_gemm_rel_err\": %.3g, \"selftest_attn_rel_err\": %.3g", ge, ae);
  }
  if (gemm_bench) {
    const int D = sam_dim(e);
    const int shapes[][3] = {{4096, 3 * D, D}, {4096, D, D}, {4096, 4 * D, D}, {4096, D, 4 * D}, {4096, 256, 2304},
                             {4096, 256, 256}, {16384, 128, 64}};
    printf(", \"gemm_us\": [");
    for (int i = 0; i < 7; ++i) {
      const int* s = shapes[i];
      float own = sam_bench_gemm(e, s[0], s[1], s[2], 0, 50);
      float cb = cublas ? sam_bench_gemm(e, s[0], s[1], s[2], 1, 50) : -1.f;
      float cb2 = cublas ? sam_bench_gemm(e, s[0], s[1], s[2], 2, 50) : -1.f;
      printf("%s{\"M\": %d, \"N\": %d, \"K\": %d, \"own\": %.1f, \"cublas_epilogue\": %.1f, \"cublas_f16\": %.1f}",
             i ? ", " : "", s[0], s[1], s[2], own, cb, cb2);
    }
    printf("]");
  }
  if (profile) {   // per-op times of eager runs (median of 5), printed to stderr
    sam_set_image(e, img.data(), h, w);
    for (int part = 0; part < 2; ++part) {
      std::vector<std::string> runs;
      for (int r = 0; r < 6; ++r) {
        std::vector<char> buf(8192);
        sam_profile(e, part, buf.data(), (int)buf.size());
        if (r) runs.push_back(buf.data());
      }
      fprintf(stderr, "%s", runs[runs.size() / 2].c_str());
    }
  }
  // one box prompt in the middle of the image (1024 frame)
  float coords[4] = {256.f, 256.f, 768.f, 768.f}, labels[2] = {2.f, 3.f};
  std::vector<double> tp, te, td, tpo, te2e, tclick;
  for (int i = 0; i < iters + 5; ++i) {
    double t0 = now_ms();
    sam_set_image(e, img.data(), h, w);
    sam_sync(e);
    double t1 = now_ms();
    sam_encode(e);
    sam_sync(e);
    double t2 = now_ms();
    sam_set_prompt(e, coords, labels, 2);
    sam_decode(e);
    sam_sync(e);
    double t3 = now_ms();
    sam_post(e);
    sam_sync(e);
    double t4 = now_ms();
    // the same chain without the syncs in between
    double t5 = now_ms();
    sam_set_image(e, img.data(), h, w);
    sam_encode(e);
    sam_set_prompt(e, coords, labels, 2);
    sam_decode(e);
    sam_post(e);
    sam_sync(e);
    double t6 = now_ms();
    // one more click on the cached embedding
    sam_set_prompt(e, coords, labels, 2);
    sam_decode(e);
    sam_post(e);
    sam_sync(e);
    double t7 = now_ms();
    if (i < 5) continue;
    tp.push_back(t1 - t0); te.push_back(t2 - t1); td.push_back(t3 - t2); tpo.push_back(t4 - t3);
    te2e.push_back(t6 - t5); tclick.push_back(t7 - t6);
  }
  printf(", \"pre_ms\": %.3f, \"enc_ms\": %.3f, \"dec_ms\": %.3f, \"post_ms\": %.3f, \"e2e_ms\": %.3f, "
         "\"click_ms\": %.3f, \"score\": %.4f, \"engine_bytes\": %zu, \"device_mem_used_mb\": %.1f}\n",
         median(tp), median(te), median(td), median(tpo), median(te2e), median(tclick), sam_get_score(e),
         sam_device_bytes(e), (free0 - free1) / 1048576.0);
  sam_destroy(e);
  return 0;
}
