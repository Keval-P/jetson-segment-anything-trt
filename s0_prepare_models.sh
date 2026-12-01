#!/bin/bash
# Code and weights, all from ungated sources. Creates venv/ on top of the board's Python 3.12 environment
# (PyTorch 2.14 / CUDA 13.2, TensorRT 10.16, ONNX Runtime GPU 1.24 and CuPy already there).
set -e
cd "$(dirname "$0")"
PYBASE=${PYBASE:-/home/nvidia/miniforge3/envs/deepstream/bin/python}
[ -d venv ] || $PYBASE -m venv --system-site-packages venv
mkdir -p third_party models data/coco
cd third_party
[ -d sam2 ] || git clone --depth 1 https://github.com/facebookresearch/sam2.git            # 2b90b9f
[ -d EfficientSAM ] || git clone --depth 1 https://github.com/yformer/EfficientSAM.git     # d525f62
(cd sam2 && SAM2_BUILD_CUDA=0 ../../venv/bin/pip install -q --no-deps --no-build-isolation -e .)
cd ..
venv/bin/pip install -q hydra-core iopath pycocotools
venv/bin/pip install -q --no-deps nvidia-modelopt==0.45.0
venv/bin/pip install -q lief "pulp<4"                  # needed by the ModelOpt Q/DQ path (quantize_int8_qdq.py)
cd models
for m in tiny small; do
  [ -f sam2.1_hiera_$m.pt ] || curl -sL -o sam2.1_hiera_$m.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_$m.pt
done
cp -n ../third_party/EfficientSAM/weights/efficient_sam_vitt.pt .
[ -f efficient_sam_vits.pt ] || unzip -o -q ../third_party/EfficientSAM/weights/efficient_sam_vits.pt.zip -x '__MACOSX/*' -d .
cd ../data/coco
if [ ! -f annotations/instances_val2017.json ]; then
  curl -sL -o ann.zip http://images.cocodataset.org/annotations/annotations_trainval2017.zip
  unzip -q -o ann.zip annotations/instances_val2017.json && rm ann.zip
fi
