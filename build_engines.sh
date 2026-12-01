#!/bin/bash
# Builds the TensorRT engines of one model with trtexec from engines/<model>/*.onnx (export_onnx.py).
# Every build holds the shared GPU lock. Build times go to results/engine_builds.jsonl.
#   encoder_fp16   encoder, FP16
#   encoder_int8   built by quantize_int8.py (TensorRT INT8 calibration), not here
#   decoder_fp16 / decoder_fp32   decoder, prompt batch 1..16 (and 1..8 points for SAM 2)
# Usage: ./build_engines.sh sam2.1-tiny [engine ...]
set -e
cd "$(dirname "$0")"
M=$1; shift
D=engines/$M
mkdir -p logs results
if [[ $M == sam2* ]]; then
  shp() { echo "point_coords:${1}x${2}x2,point_labels:${1}x${2},mask_input:${1}x1x256x256,has_mask:${1},single_mask:${1}"; }
  DEC_SHAPES="--minShapes=$(shp 1 1) --optShapes=$(shp 1 3) --maxShapes=$(shp 16 8)"
else
  shp() { echo "point_coords:${1}x6x2,point_labels:${1}x6"; }
  DEC_SHAPES="--minShapes=$(shp 1) --optShapes=$(shp 1) --maxShapes=$(shp 16)"
fi
build() {
  local name=$1; shift
  [ -f $D/$name.engine ] && { echo "have $D/$name.engine"; return 0; }
  if flock ~/.gpu.lock trtexec --saveEngine=$D/$name.engine --skipInference --memPoolSize=workspace:2048 "$@" \
       > logs/build_${M}_$name.log 2>&1; then
    # trtexec's own build time (the time spent waiting for the GPU lock is not counted)
    local bs=$(grep -oP "Engine built in \K[0-9.]+" logs/build_${M}_$name.log | head -1)
    echo "{\"model\": \"$M\", \"engine\": \"$name\", \"build_s\": ${bs:-null}, \"build_s_source\": \"trtexec log\", \"mb\": $(du -m $D/$name.engine | cut -f1)}" \
      >> results/engine_builds.jsonl
    echo "built $D/$name.engine in ${bs} s"
  else
    echo "FAILED $name, see logs/build_${M}_$name.log"; tail -5 logs/build_${M}_$name.log; return 1
  fi
}
targets=${@:-encoder_fp16 decoder_fp16 decoder_fp32}
for t in $targets; do
  case $t in
    encoder_fp16) build encoder_fp16 --onnx=$D/encoder.onnx --fp16 ;;
    encoder_fp32) build encoder_fp32 --onnx=$D/encoder.onnx ;;
    encoder_int8) echo "encoder_int8 is built by quantize_int8.py (TensorRT calibration)" ;;
    encoder_fp8)  build encoder_fp8 --onnx=$D/encoder.onnx --fp16 --fp8 ;;
    decoder_fp16) build decoder_fp16 --onnx=$D/decoder.onnx --fp16 $DEC_SHAPES ;;
    decoder_fp32) build decoder_fp32 --onnx=$D/decoder.onnx $DEC_SHAPES ;;
  esac
done
