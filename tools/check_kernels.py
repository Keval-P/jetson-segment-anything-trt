"""Checks the custom kernels against PyTorch on the evaluation images:
- preprocess vs bench.torch_pre: max abs difference of the normalised 1024 x 1024 tensor
- upsample_mask (bilinear and bicubic) vs F.interpolate + threshold on the same logits: share of equal pixels
Logits come from the FP16 decoder engine (whatever the step-4 pipeline produces). Writes results/kernel_check.json."""
import json
import sys
from pathlib import Path

import cupy as cp
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import bench  # noqa: E402
import common as C  # noqa: E402
from gpu_pipeline import GpuPipeline  # noqa: E402


def main():
    data = C.load_images(limit=20)
    out = {}
    for name in ("sam2.1-tiny", "efficientsam-ti"):
        p = GpuPipeline(name)
        mode = C.MODELS[name]["upsample"]
        pre_diff, eq, n_pix, n_diff = [], [], 0, 0
        for item in data:
            x = p.pre(item["img"])
            p.sync()
            ref = bench.torch_pre(item["img"]).cpu().numpy()
            pre_diff.append(float(np.abs(cp.asnumpy(x) - ref).max()))
            p.enc()
            for inst in item["instances"]:
                coords, labels = C.pack_prompt(p.fam, C.prompts_for(inst)["box"], item["h"], item["w"])
                p.dec(None, coords[None], labels[None], [1.0])
                p.post(None, item["h"], item["w"])
                mine = p.to_host(None)
                lg = torch.from_numpy(p.logits_host(1))
                theirs = (F.interpolate(lg, (item["h"], item["w"]), mode=mode, align_corners=False)[0, 0] > 0).numpy()
                n_pix += mine.size
                n_diff += int((mine != theirs).sum())
                eq.append(float((mine == theirs).mean()))
        out[name] = {"pre_max_abs_diff": max(pre_diff), "upsample_mode": mode, "masks": len(eq),
                     "pixels": n_pix, "pixels_different": n_diff, "min_equal_share": min(eq)}
        print(name, out[name], flush=True)
        del p
    (C.RESULTS / "kernel_check.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
