"""Checks that the encoder/decoder modules in models.py give the same masks as the official predictors
(SAM2ImagePredictor.predict and EfficientSam.forward), on the first images of the evaluation set, FP32.
Prints IoU between the two per prompt kind; writes results/parity.json."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench  # noqa: E402
import common as C  # noqa: E402
import models  # noqa: E402

N = 10


@torch.inference_mode()
def official_sam2(m, item, inst, kind):
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    pred = official_sam2.pred = getattr(official_sam2, "pred", None) or SAM2ImagePredictor(m)
    if getattr(official_sam2, "img", None) is not item["img"]:
        pred.set_image(item["img"])
        official_sam2.img = item["img"]
    if kind == "box":
        masks, scores, _ = pred.predict(box=np.array(inst["box_xyxy"]), multimask_output=False)
        return masks[0] > 0
    masks, scores, _ = pred.predict(point_coords=np.array([inst["point"]], np.float32), point_labels=np.array([1]),
                                    multimask_output=True)
    return masks[int(np.argmax(scores))] > 0


@torch.inference_mode()
def official_esam(m, item, inst, kind):
    img = torch.from_numpy(item["img"]).permute(2, 0, 1)[None].float().cuda() / 255.0
    if kind == "box":
        x0, y0, x1, y1 = inst["box_xyxy"]
        pts, lab = [[[[x0, y0], [x1, y1]]]], [[[2, 3]]]
    else:
        pts, lab = [[[inst["point"]]]], [[[1]]]
    logits, iou = m(img, torch.tensor(pts, dtype=torch.float32).cuda(), torch.tensor(lab).cuda())
    best = int(torch.argmax(iou[0, 0]))
    return (logits[0, 0, best] >= 0).cpu().numpy()


def main():
    data = C.load_images(limit=N)
    out = {}
    for name in C.MODEL_ORDER:
        full = models.load_full(name)
        enc, dec, fam = models.load(name)
        mode = C.MODELS[name]["upsample"]
        ious = {"box": [], "point": []}
        for item in data:
            with torch.inference_mode():
                feats = enc(bench.torch_pre(item["img"]))
            for inst in item["instances"]:
                for kind in ("box", "point"):
                    coords, labels = C.pack_prompt(fam, C.prompts_for(inst)[kind], item["h"], item["w"])
                    with torch.inference_mode():
                        lg = dec(*models.decoder_inputs(fam, feats, coords[None], labels[None],
                                                        single_mask=[1.0 if kind == "box" else 0.0]))[0]
                        mine = bench.torch_post(lg, item["h"], item["w"], mode)[0].cpu().numpy()
                    ref = (official_sam2 if fam == "sam2" else official_esam)(full, item, inst, kind)
                    ious[kind].append(C.iou(mine, ref))
        official_sam2.pred = None
        out[name] = {k: {"mean_iou": round(float(np.mean(v)), 6), "min_iou": round(float(np.min(v)), 6),
                         "n": len(v)} for k, v in ious.items()}
        print(name, out[name], flush=True)
        del full, enc, dec
        torch.cuda.empty_cache()
    (C.RESULTS / "parity.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
