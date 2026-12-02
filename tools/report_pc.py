"""results/pc_rtx3050/results.jsonl + the pure CUDA JSON files next to it -> results/pc_rtx3050/tables.md.
Last summary line per configuration wins. Nothing is computed here that is not in a kept run."""
import json
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results" / "pc_rtx3050"
STEPS = {"1_pytorch": "1. PyTorch", "2_ort": "2. ONNX Runtime", "3_trt": "3. TensorRT",
         "4_kernels": "4. TensorRT + CUDA kernels", "7_pure_cuda": "7. Pure CUDA"}
MODELS = ["efficientsam-ti", "efficientsam-s"]


def f(x, nd=1):
    if x is None:
        return "–"
    return f"{x:,.{nd}f}" if isinstance(x, (int, float)) else str(x)


def main():
    S = {}
    for line in open(R / "results.jsonl"):
        r = json.loads(line)
        if r.get("type") == "summary":
            S[(r["step"], r["model"], r["prec"], r["variant"])] = r
    out = ["# PC results: RTX 3050 6 GB (sm_86)\n",
           "Same scripts, data (50 COCO images, 149 objects, 298 prompts) and protocol as the Jetson tables in "
           "`../tables.md`; median of 3 runs. Latency in ms. GPU memory = device memory of the benchmark process "
           "(nvidia-smi, peak; includes the CUDA context). mIoU in %.\n"]
    out.append("## Main table\n")
    out.append("| Step | Model | Precision | Variant | Pre | Encoder | Decoder | Post | End-to-end | GPU mem MB "
               "| Process RSS MB | mIoU GT box | mIoU GT point | vs FP32 |")
    out.append("|" + "---|" * 14)
    order = lambda k: (MODELS.index(k[1]) if k[1] in MODELS else 9, list(STEPS).index(k[0]))
    for k in sorted([k for k in S if k[0] in STEPS], key=order):
        s = S[k]
        out.append(f"| {STEPS[k[0]]} | {k[1]} | {k[2]} | {k[3]} | {f(s.get('pre_ms'), 2)} | {f(s.get('enc_ms'))} "
                   f"| {f(s.get('dec_ms'), 2)} | {f(s.get('post_ms'), 2)} | {f(s.get('e2e_ms'))} "
                   f"| {f(s.get('gpu_mem_proc_peak_mb'), 0)} | {f(s.get('max_rss_mb'), 0)} "
                   f"| {f(s.get('miou_gt_box'), 2)} | {f(s.get('miou_gt_point'), 2)} "
                   f"| {'(reference)' if k[0] == '1_pytorch' and k[2] == 'fp32' else f(s.get('miou_ref'), 2)} |")
    out.append("\n## Interactive clicks (encoder once per image, 3 clicks per object)\n")
    out.append("A click = prompt upload + decoder + mask upscale + connected components.\n")
    out.append("| Step | Model | Variant | ms per click | p90 | Encoder ms | mIoU click 1 | 2 | 3 |")
    out.append("|" + "---|" * 9)
    for k in sorted([k for k in S if k[0] in ("6_graphs", "5_interactive", "7_pure_cuda_interactive")],
                    key=lambda k: (MODELS.index(k[1]) if k[1] in MODELS else 9, k[0])):
        s = S[k]
        name = {"6_graphs": "6. TensorRT + CUDA graph", "5_interactive": "5. TensorRT",
                "7_pure_cuda_interactive": "7. Pure CUDA"}[k[0]]
        out.append(f"| {name} | {k[1]} | {k[3]} | {f(s.get('click_ms'), 2)} | {f(s.get('click_p90_ms'), 2)} "
                   f"| {f(s.get('enc_ms'))} | {f(s.get('miou_click1'), 2)} | {f(s.get('miou_click2'), 2)} "
                   f"| {f(s.get('miou_click3'), 2)} |")
    for m in MODELS:
        p = R / f"pure_cuda_bench_{m}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        b, c = d["sam_bench"], d["sam_bench_cublas"]
        out.append(f"\n## Pure CUDA engine, {m}: stand-alone C++ benchmark (`sam_bench`)\n")
        out.append("No Python in the process; one 640 x 480 synthetic image and a box prompt, a stream sync after "
                   "each phase. End-to-end here is the chain without the syncs in between.\n")
        out.append("| GEMM | Pre | Encoder | Decoder | Post | End-to-end | One more click | Device memory MB |")
        out.append("|---|---|---|---|---|---|---|---|")
        rows = [("own (mma.sync)", b), ("own, FP16-accumulate flash attention", d.get("sam_bench_fa16")),
                ("cuBLAS + epilogue kernel", c)]
        for name, x in [r for r in rows if r[1]]:
            out.append(f"| {name} | {f(x['pre_ms'], 2)} | {f(x['enc_ms'], 2)} | {f(x['dec_ms'], 2)} "
                       f"| {f(x['post_ms'], 3)} | {f(x['e2e_ms'], 2)} | {f(x['click_ms'], 2)} "
                       f"| {f(x['device_mem_used_mb'], 0)} |")
        out.append(f"\nSelf-test against reference kernels: GEMM max rel. error {b['selftest_gemm_rel_err']:.1e}, "
                   f"flash attention {b['selftest_attn_rel_err']:.1e}.\n")
        out.append("GEMM ablation, every GEMM shape of the network (µs per call, median of 50, FP16 output). "
                   "cuBLAS + epilogue = cublasGemmEx (FP32 compute) into FP32 + the engine's epilogue as a "
                   "separate kernel, which is what the engine runs in the cuBLAS build; cuBLAS FP16 = cuBLAS "
                   "writing FP16 itself, the GEMM alone:\n")
        out.append("| M | N | K | own | cuBLAS + epilogue | cuBLAS FP16 | own / cuBLAS FP16 |")
        out.append("|---|---|---|---|---|---|---|")
        for g in c["gemm_us"]:
            out.append(f"| {g['M']} | {g['N']} | {g['K']} | {f(g['own'])} | {f(g['cublas_epilogue'])} "
                       f"| {f(g['cublas_f16'])} | {g['own'] / g['cublas_f16']:.2f} |")
        out.append("\nWhere the time goes (eager run with an event between ops, ms; graphs remove most of the "
                   "launch gaps):\n")
        out.append("| Op | ms |")
        out.append("|---|---|")
        fa = d.get("profile_fa16_ms", {})
        if fa:
            out[-2] = "| Op | ms | with FP16-accumulate flash attention |"
            out[-1] = "|---|---|---|"
        for k, v in d["profile_ms"].items():
            out.append(f"| {k} | {v:.3f} |" + (f" {fa[k]:.3f} |" if k in fa else ""))
    for m in MODELS:
        p = R / f"pure_cuda_layers_{m}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        out.append(f"\n## Pure CUDA per-layer parity against PyTorch FP32, {m} ({d['images']} images, "
                   f"{d['prompts']} prompts)\n")
        out.append("Cosine similarity and max |diff| / max |ref| of each tensor (mean over images, and the worst image). The decoder rows are given the PyTorch image embedding, so they measure the "
                   "decoder alone.\n")
        out.append("| Tensor | cosine | worst | rel. max error | worst |")
        out.append("|---|---|---|---|---|")
        for sec in ("encoder", "decoder_given_fp32_embedding"):
            for k, v in d[sec].items():
                name = ("decoder " if sec != "encoder" else "") + k
                out.append(f"| {name} | {v['cos']['mean']:.6f} | {v['cos']['worst']:.6f} "
                           f"| {v['rel_max']['mean']:.4f} | {v['rel_max']['worst']:.4f} |")
        a, b = d["lowres_mask_iou_decoder_only"], d["lowres_mask_iou_full_chain"]
        out.append(f"\n256 x 256 mask IoU against PyTorch FP32: decoder alone {100 * a['mean']:.2f} % (min "
                   f"{100 * a['min']:.2f}), full chain {100 * b['mean']:.2f} % (min {100 * b['min']:.2f}).")
    p = R / "engine_builds.jsonl"
    if p.exists():
        out.append("\n## TensorRT engine builds on the PC\n")
        out.append("| Model | Engine | Build s | MB | TensorRT |")
        out.append("|---|---|---|---|---|")
        for line in open(p):
            r = json.loads(line)
            out.append(f"| {r['model']} | {r['engine']} | {r['build_s']} | {r['mb']} | {r.get('trt', '')} |")
    (R / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
