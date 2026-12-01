"""Builds results/tables.md from results/results.jsonl (summary lines: medians of 3 repetitions) and the small
JSON files next to it. Nothing is computed here that is not in a kept run."""
import json

import common as C

STEP_NAMES = {"1_pytorch": "1. PyTorch", "2_ort": "2. ONNX Runtime", "3_trt": "3. TensorRT",
              "4_kernels": "4. TensorRT + CUDA kernels"}


def load():
    summ = {}
    for line in open(C.RESULTS / "results.jsonl"):
        r = json.loads(line)
        if r.get("type") == "summary":
            summ[(r["step"], r["model"], r["prec"], r["variant"])] = r   # last summary wins
    return summ


def f(x, nd=1):
    if x is None:
        return "–"
    if isinstance(x, (int, float)):
        return f"{x:,.{nd}f}"
    return str(x)


def main():
    S = load()
    out = []
    mk = lambda k: (list(STEP_NAMES).index(k[0]) if k[0] in STEP_NAMES else 9,
                    C.MODEL_ORDER.index(k[1]) if k[1] in C.MODEL_ORDER else 9)
    main_keys = sorted([k for k in S if k[0] in STEP_NAMES], key=mk)

    out.append("## Main table (median of 3 runs over 50 images / 298 prompts)\n")
    out.append("Latency in ms. Encoder = once per image. Decoder = one prompt (median over 149 box + 149 point "
               "prompts). Post = mask upscale to the image size + threshold (+ area / bbox in step 4). "
               "CC = connected components of the mask (step 4 only). End-to-end = pre + encoder + decoder + post "
               "for the first prompt of an image. Peak RAM = system memory in use above idle during the run (MB). "
               "mIoU in %: against the COCO GT masks (box / point prompts) and against the FP32 PyTorch masks.\n")
    out.append("| Step | Model | Precision | Variant | Pre | Encoder | Decoder | Post | CC | End-to-end | Peak RAM "
               "| Process RSS | GPU % | Power W | mIoU GT box | mIoU GT point | mIoU vs FP32 |")
    out.append("|" + "---|" * 17)
    for k in main_keys:
        s = S[k]
        if s.get("status") != "ok":
            out.append(f"| {STEP_NAMES[k[0]]} | {k[1]} | {k[2]} | {k[3]} | **{s['status']}** | {s.get('note', '')} |"
                       + " |" * 11)
            continue
        out.append(f"| {STEP_NAMES[k[0]]} | {k[1]} | {k[2]} | {k[3]} | {f(s.get('pre_ms'), 2)} | {f(s.get('enc_ms'))} "
                   f"| {f(s.get('dec_ms'), 2)} | {f(s.get('post_ms'), 2)} | {f(s.get('cc_ms'), 2)} "
                   f"| {f(s.get('e2e_ms'))} | {f(s.get('peak_ram_delta_mb'), 0)} | {f(s.get('max_rss_mb'), 0)} "
                   f"| {f(s.get('gpu_util_pct'), 0)} | {f(s.get('power_in_w'))} | {f(s.get('miou_gt_box'), 2)} "
                   f"| {f(s.get('miou_gt_point'), 2)} | {f(s.get('miou_ref'), 2)} |")

    # speedup ladder per model: best row per step against step 1 FP32
    out.append("\n## Speed-up ladder (against PyTorch FP32, same model)\n")
    out.append("Per step, the configuration with the lowest end-to-end latency among those whose masks agree with "
               "the FP32 masks at >= 99 % mIoU.\n")
    out.append("| Model | Step | Precision / variant | Encoder ms | × | Decoder ms | × | End-to-end ms | × "
               "| mIoU vs FP32 |")
    out.append("|" + "---|" * 10)
    for model in C.MODEL_ORDER:
        base = S.get(("1_pytorch", model, "fp32", "eager"))
        if not base:
            continue
        out.append(f"| {model} | 1. PyTorch (baseline) | fp32 / eager | {f(base['enc_ms'])} | 1.00× "
                   f"| {f(base['dec_ms'], 2)} | 1.00× | {f(base['e2e_ms'])} | 1.00× | (reference) |")
        for step in STEP_NAMES:
            # fastest configuration of the step that keeps the masks: mIoU against the FP32 masks >= 99 %
            rows = [S[k] for k in main_keys if k[0] == step and k[1] == model and S[k].get("status") == "ok"
                    and (S[k].get("miou_ref") or 100) >= 99.0]
            if not rows:
                continue
            best = min(rows, key=lambda s: s["e2e_ms"])
            out.append(f"| {model} | {STEP_NAMES[step]} | {best['prec']} / {best['variant']} | {f(best['enc_ms'])} "
                       f"| {f(base['enc_ms'] / best['enc_ms'], 2)}× | {f(best['dec_ms'], 2)} "
                       f"| {f(base['dec_ms'] / best['dec_ms'], 2)}× | {f(best['e2e_ms'])} "
                       f"| {f(base['e2e_ms'] / best['e2e_ms'], 2)}× | {f(best.get('miou_ref'), 2)} |")

    # interactive
    ik = sorted([k for k in S if k[0] in ("5_interactive", "6_graphs")], key=mk)
    if ik:
        out.append("\n## Interactive clicking (steps 5 and 6)\n")
        out.append("Per click: prompt upload + decoder + mask upscale + connected components, with the image "
                   "embedding cached (\"cached\") or recomputed on every click (\"re-encode\"). 149 objects x 3 "
                   "simulated clicks per run. mIoU against COCO GT after 1, 2 and 3 clicks.\n")
        out.append("| Model | Variant | Precision | Click ms (median) | Click 1 | Clicks 2-3 | p90 | Encoder ms (once per "
                   "image) | mIoU @1 | @2 | @3 | Peak RAM | GPU % | Power W |")
        out.append("|" + "---|" * 14)
        for k in ik:
            s = S[k]
            out.append(f"| {k[1]} | {k[3]} | {k[2]} | {f(s.get('click_ms'), 2)} | {f(s.get('click1_ms'), 2)} "
                       f"| {f(s.get('click2plus_ms'), 2)} | {f(s.get('click_p90_ms'), 2)} | {f(s.get('enc_ms'))} "
                       f"| {f(s.get('miou_click1'), 2)} | {f(s.get('miou_click2'), 2)} | {f(s.get('miou_click3'), 2)} "
                       f"| {f(s.get('peak_ram_delta_mb'), 0)} | {f(s.get('gpu_util_pct'), 0)} "
                       f"| {f(s.get('power_in_w'))} |")

    bk = [k for k in S if k[0] == "6_batch"]
    if bk:
        out.append("\n## Batched prompts (step 6)\n")
        out.append("One decoder call for B one-click prompts on the same cached embedding, plus the upscale of all B "
                   "masks. IoU vs B=1 = every batched mask against the same prompt decoded alone.\n")
        out.append("| Model | B | CUDA graph | ms per call | ms per prompt | prompts/s | mIoU vs B=1 | min IoU vs B=1 |")
        out.append("|" + "---|" * 8)
        bk.sort(key=lambda k: (C.MODEL_ORDER.index(k[1]), S[k]["graph"], S[k]["batch"]))
        for k in bk:
            s = S[k]
            out.append(f"| {k[1]} | {s['batch']} | {'yes' if s['graph'] else 'no'} | {f(s['call_ms'], 2)} "
                       f"| {f(s['per_prompt_ms'], 3)} | {f(1000 / s['per_prompt_ms'], 0)} "
                       f"| {f(s.get('miou_vs_b1'), 2)} | {f(s.get('min_iou_vs_b1'), 2)} |")

    p = C.RESULTS / "engine_builds.jsonl"
    if p.exists():
        out.append("\n## TensorRT engine builds\n")
        out.append("Build time as reported by trtexec (or measured around the build call for the INT8 engines, "
                   "which includes calibration). Times do not include waiting for the shared GPU lock.\n")
        out.append("| Model | Engine | Build s | Size MB | Note |")
        out.append("|---|---|---|---|---|")
        seen = {}
        for line in open(p):
            r = json.loads(line)
            seen[(r["model"], r["engine"])] = r
        for (m, e), r in sorted(seen.items(), key=lambda x: (C.MODEL_ORDER.index(x[0][0]), x[0][1])):
            out.append(f"| {m} | {e} | {f(r['build_s'], 0)} | {r['mb']} | {r.get('note', '')} |")

    p = C.RESULTS / "parity.json"
    if p.exists():
        out.append("\n## Parity of the exported modules with the official predictors (FP32, first 10 images)\n")
        out.append("| Model | Box prompts: mean IoU | min IoU | Point prompts: mean IoU | min IoU |")
        out.append("|---|---|---|---|---|")
        for m, r in json.loads(p.read_text()).items():
            out.append(f"| {m} | {r['box']['mean_iou']:.6f} | {r['box']['min_iou']:.6f} | {r['point']['mean_iou']:.6f} "
                       f"| {r['point']['min_iou']:.6f} |")
    (C.RESULTS / "tables.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
