"""Step 0: pick the evaluation set from COCO val2017 and download the images.

- 50 images, up to 4 instances each (not crowd, mask area >= 2000 px), chosen with a fixed seed.
- Prompts per instance: the GT box (COCO bbox) and one positive click at the mask pixel farthest from the mask
  border (maximum of the distance transform), so every step and every model sees exactly the same prompts.
- 64 other val2017 images (no overlap) for INT8 calibration of the encoders.

Writes data/subset.json (image list, prompts and the COCO polygons / RLE of the chosen instances, small enough to
keep in the repository) and downloads the images to data/coco/val2017/.
Needs data/coco/annotations/instances_val2017.json (from annotations_trainval2017.zip).
"""
import json
import random
import urllib.request

import cv2
import numpy as np
from pycocotools import mask as mu
from pycocotools.coco import COCO

import common as C

N_IMAGES, N_CALIB, MAX_INST, MIN_AREA, SEED = 50, 64, 4, 2000, 0


def fetch(url, dst):
    if not dst.exists():
        urllib.request.urlretrieve(url, dst)


def main():
    coco = COCO(str(C.COCO / "annotations" / "instances_val2017.json"))
    licenses = {l["id"]: l for l in coco.dataset["licenses"]}
    rng = random.Random(SEED)
    ids = sorted(coco.getImgIds())
    rng.shuffle(ids)
    (C.COCO / "val2017").mkdir(parents=True, exist_ok=True)
    images, calib, used = [], [], set()
    for iid in ids:
        if len(images) >= N_IMAGES:
            break
        info = coco.loadImgs(iid)[0]
        anns = [a for a in coco.loadAnns(coco.getAnnIds(imgIds=iid, iscrowd=False)) if a["area"] >= MIN_AREA]
        if not anns:
            continue
        rng.shuffle(anns)
        insts = []
        for a in anns[:MAX_INST]:
            m = coco.annToMask(a).astype(np.uint8)
            dt = cv2.distanceTransform(np.pad(m, 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
            y, x = np.unravel_index(int(np.argmax(dt)), dt.shape)
            bx, by, bw, bh = a["bbox"]
            insts.append({"ann_id": a["id"], "category": coco.loadCats(a["category_id"])[0]["name"],
                          "area": a["area"], "box_xyxy": [bx, by, bx + bw, by + bh], "point": [int(x), int(y)],
                          "segmentation": a["segmentation"]})
        fetch(info["coco_url"], C.COCO / "val2017" / info["file_name"])
        images.append({"id": iid, "file": info["file_name"], "url": info["coco_url"], "h": info["height"],
                       "w": info["width"], "license": licenses[info["license"]]["name"],
                       "flickr_url": info.get("flickr_url"), "instances": insts})
        used.add(iid)
    for iid in ids:
        if len(calib) >= N_CALIB:
            break
        if iid in used:
            continue
        info = coco.loadImgs(iid)[0]
        fetch(info["coco_url"], C.COCO / "val2017" / info["file_name"])
        calib.append({"id": iid, "file": info["file_name"], "url": info["coco_url"],
                      "license": licenses[info["license"]]["name"]})
    out = {"source": "COCO val2017 (instances_val2017.json)", "seed": SEED, "min_area": MIN_AREA,
           "images": images, "calib": calib}
    (C.DATA / "subset.json").write_text(json.dumps(out))
    n = sum(len(i["instances"]) for i in images)
    print(f"{len(images)} images, {n} instances, {len(calib)} calibration images")
    # sanity: the GT masks decode at the image size
    for im in images[:3]:
        for a in im["instances"]:
            seg = a["segmentation"]
            rle = mu.merge(mu.frPyObjects(seg, im["h"], im["w"])) if isinstance(seg, list) else \
                mu.frPyObjects(seg, im["h"], im["w"])
            assert mu.decode(rle).shape == (im["h"], im["w"])


if __name__ == "__main__":
    main()
