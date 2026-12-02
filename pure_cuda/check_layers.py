"""Per-layer parity of the pure CUDA engine against PyTorch FP32 (the official EfficientSAM modules).

For the first --images images of data/subset.json:
- encoder: the token stream after the patch embedding and after each of the 12 ViT blocks, and the neck output
  (the image embedding), each from the engine's own pre-processing vs PyTorch's (bench.torch_pre);
- decoder alone: the PyTorch FP32 image embedding is loaded into the engine, so only the decoder differs; then
  the decoder tokens, the updated image keys, the upscaled features, the IoU predictions and the 256 x 256 logits
  for the box and the point prompt of every object;
- the full chain: the low-resolution mask of the engine (its own embedding) vs PyTorch.
Reported per tensor: cosine similarity, max |diff| / max |ref|, and for logits the IoU of the >0 masks.
Writes results/pc_rtx3050/pure_cuda_layers.json.
Usage: python pure_cuda/check_layers.py --model efficientsam-ti --weights esam_ti.bin [--images 10]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench  # noqa: E402
import common as C  # noqa: E402
import models  # noqa: E402
from sam_cuda import SamCuda  # noqa: E402


def cmp(a, b):
    a = np.asarray(a, np.float64).reshape(-1)
    b = np.asarray(b, np.float64).reshape(-1)
    cos = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    return {"cos": cos, "rel_max": float(np.abs(a - b).max() / (np.abs(b).max() + 1e-30))}


def agg(rows):
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = {"mean": float(np.mean(v)), "worst": float(min(v) if k in ("cos", "iou") else max(v))}
    return out


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="efficientsam-ti")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", type=int, default=10)
    ap.add_argument("--out", default=str(C.RESULTS / "pure_cuda_layers.json"))
    a = ap.parse_args()
    m = models.load_full(a.model)
    enc = m.image_encoder
    eng = SamCuda(a.weights, graphs=False)
    data = C.load_images(limit=a.images)
    acts = {}
    hooks = [blk.register_forward_hook(lambda mod, i, o, n=n: acts.__setitem__(n, o)) for n, blk in enumerate(enc.blocks)]
    hooks.append(enc.patch_embed.register_forward_hook(lambda mod, i, o: acts.__setitem__("patch", o)))
    layer_rows = {}
    dec_rows = {k: [] for k in ("queries", "keys", "u1", "iou", "logits")}
    dec_iou, full_iou = [], []
    from efficient_sam.efficient_sam_encoder import get_abs_pos
    dense_pe = m.prompt_encoder.get_dense_pe()
    for item in data:
        x = bench.torch_pre(item["img"])
        emb = enc(x)                                                              # [1,256,64,64]
        # patch embedding + position, the engine's "block 0" state
        p = acts["patch"].permute(0, 2, 3, 1)
        p = (p + get_abs_pos(enc.pos_embed, True, [64, 64])).reshape(4096, -1)
        eng.set_image(item["img"])
        states = [("patch+pos", p)] + [(f"block{n}", acts[n].reshape(4096, -1)) for n in range(len(enc.blocks))]
        for n, (name, ref) in enumerate(states):
            eng.encode_blocks(n)
            eng.sync()
            layer_rows.setdefault(name, []).append(cmp(eng.tensor("resid"), ref.cpu().numpy()))
        eng.encode()
        eng.sync()
        emb_tok = emb[0].permute(1, 2, 0).reshape(4096, 256).cpu().numpy()
        layer_rows.setdefault("neck (image embedding)", []).append(cmp(eng.tensor("embed"), emb_tok))
        eng_emb = eng.tensor("embed")
        for inst in item["instances"]:
            for kind in bench.KINDS:
                coords, labels = C.pack_prompt("esam", C.prompts_for(inst)[kind], item["h"], item["w"])
                n_real = int((labels != -1).sum())
                ct, lt = torch.from_numpy(coords)[None].cuda(), torch.from_numpy(labels)[None].cuda()
                sparse = m.prompt_encoder(ct, lt)
                cap = {}
                hk = m.mask_decoder.transformer.register_forward_hook(lambda mod, i, o: cap.__setitem__("t", o))
                hu = m.mask_decoder.final_output_upscaling_layers[-1].register_forward_hook(
                    lambda mod, i, o: cap.__setitem__("u", o))
                masks, iou = m.mask_decoder.predict_masks(emb, dense_pe, sparse)
                hk.remove(); hu.remove()
                best = int(torch.argmax(iou[0, 1:]))
                ref_logits = masks[0, 1 + best].cpu().numpy()
                # decoder alone: PyTorch embedding into the engine
                eng.put_tensor("embed", emb_tok)
                eng.set_prompt(coords[:n_real], labels[:n_real])
                eng.decode()
                eng.sync()
                hs, src = cap["t"]
                dec_rows["queries"].append(cmp(eng.tensor("queries")[: 11 * 256], hs[0].cpu().numpy()))
                dec_rows["keys"].append(cmp(eng.tensor("keys"), src[0].cpu().numpy()))
                dec_rows["u1"].append(cmp(eng.tensor("u1"), cap["u"][0].permute(1, 2, 0).cpu().numpy()))
                dec_rows["iou"].append(cmp(eng.tensor("iou"), iou[0].cpu().numpy()))
                lg = eng.tensor("logits")
                dec_rows["logits"].append(cmp(lg, ref_logits))
                dec_iou.append(C.iou(lg.reshape(256, 256) > 0, ref_logits > 0))
                # full chain: engine embedding
                eng.put_tensor("embed", eng_emb)
                eng.decode()
                eng.sync()
                full_iou.append(C.iou(eng.tensor("logits").reshape(256, 256) > 0, ref_logits > 0))
    for h in hooks:
        h.remove()
    rep = {"model": a.model, "images": len(data), "prompts": len(dec_iou),
           "encoder": {k: agg(v) for k, v in layer_rows.items()},
           "decoder_given_fp32_embedding": {k: agg(v) for k, v in dec_rows.items()},
           "lowres_mask_iou_decoder_only": {"mean": float(np.mean(dec_iou)), "min": float(np.min(dec_iou))},
           "lowres_mask_iou_full_chain": {"mean": float(np.mean(full_iou)), "min": float(np.min(full_iou))}}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    for k, v in rep["encoder"].items():
        print(f"{k:24s} cos {v['cos']['mean']:.6f} (worst {v['cos']['worst']:.6f})  rel_max {v['rel_max']['mean']:.4f}")
    for k, v in rep["decoder_given_fp32_embedding"].items():
        print(f"dec {k:20s} cos {v['cos']['mean']:.6f} (worst {v['cos']['worst']:.6f})  rel_max {v['rel_max']['mean']:.4f}")
    print("low-res mask IoU, decoder only:", rep["lowres_mask_iou_decoder_only"])
    print("low-res mask IoU, full chain:  ", rep["lowres_mask_iou_full_chain"])


if __name__ == "__main__":
    main()
