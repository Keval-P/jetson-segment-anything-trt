"""Result images for the README: masks of the step-4 pipeline (TensorRT FP16 + CUDA kernels) drawn over a few
evaluation images, box prompts on the left half of each figure, one-click point prompts on the right.
Writes images/<model>_<coco id>.jpg and images/CREDITS.txt."""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
from gpu_pipeline import GpuPipeline  # noqa: E402

# overlays are derivative works: only photos whose Flickr licence allows that (CC BY, or no known restrictions)
OK_LICENSES = {"Attribution License", "No known copyright restrictions"}
N_PICK = 3
COLORS = [(230, 25, 75), (60, 180, 75), (0, 130, 200), (245, 130, 48)]
OUT = C.ROOT / "images"


def overlay(img, masks, prompts, kind):
    vis = img.copy().astype(np.float32)
    for i, m in enumerate(masks):
        c = np.array(COLORS[i % 4], np.float32)
        vis[m] = 0.45 * vis[m] + 0.55 * c
    vis = vis.astype(np.uint8)
    for i, (m, inst) in enumerate(zip(masks, prompts)):
        c = COLORS[i % 4]
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cs, -1, c, 2)
        if kind == "box":
            x0, y0, x1, y1 = [int(round(v)) for v in inst["box_xyxy"]]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 255, 255), 1)
        else:
            cv2.circle(vis, tuple(inst["point"]), 6, (255, 255, 255), -1)
            cv2.circle(vis, tuple(inst["point"]), 6, c, 2)
    return vis


def main():
    OUT.mkdir(exist_ok=True)
    data = C.load_images()
    sub = C.load_subset()["images"]
    pick = [i for i, im in enumerate(sub) if im["license"] in OK_LICENSES and len(im["instances"]) >= 2][:N_PICK]
    credits = []
    for name in ("sam2.1-small", "efficientsam-s"):
        p = GpuPipeline(name)
        for ii in pick:
            item = data[ii]
            p.pre(item["img"])
            p.enc()
            panels = []
            for kind in ("box", "point"):
                masks = []
                for inst in item["instances"]:
                    coords, labels = C.pack_prompt(p.fam, C.prompts_for(inst)[kind], item["h"], item["w"])
                    p.dec(None, coords[None], labels[None], [1.0 if kind == "box" else 0.0])
                    p.post(None, item["h"], item["w"])
                    masks.append(p.to_host(None))
                panels.append(overlay(item["img"], masks, item["instances"], kind))
            fig = np.concatenate([panels[0], np.full((item["h"], 8, 3), 255, np.uint8), panels[1]], axis=1)
            scale = 960 / fig.shape[1]
            fig = cv2.resize(fig, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            path = OUT / f"{name}_{item['id']}.jpg"
            cv2.imwrite(str(path), fig[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])
            print(path, item["file"])
            credits.append(f"{path.name}: COCO {item['file']}, {sub[ii]['license']}, {sub[ii]['flickr_url']}")
        del p
    (OUT / "CREDITS.txt").write_text("Source photos (COCO val2017, from Flickr):\n" + "\n".join(credits) + "\n")


if __name__ == "__main__":
    main()
