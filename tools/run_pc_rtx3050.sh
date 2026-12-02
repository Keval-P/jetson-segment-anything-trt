#!/bin/bash
# The x86 PC runs behind results/pc_rtx3050/ (RTX 3050 6 GB, sm_86): the PyTorch / ONNX Runtime / TensorRT
# baselines of steps 1-6 and the pure CUDA engine of step 7, EfficientSAM only, on the same GPU.
# Every GPU job holds the GPU lock ($GPU_LOCK) and is a few minutes at most.
#
# Environment (set by the caller): PY (Python with PyTorch, ONNX Runtime GPU, TensorRT, CuPy), SAM_MODELS,
# SAM_ENGINES, SAM_THIRD, SAM_COCO, SAM_REFS (data outside this folder), SAM_RESULTS=results/pc_rtx3050,
# WEIGHTS_DIR (pure CUDA weight files), BUILD (CMake build dir of pure_cuda), BUILD_CUBLAS (the same with
# -DSAM_CUBLAS_ABLATION=ON).
# Usage: tools/run_pc_rtx3050.sh baselines|purecuda efficientsam-ti|efficientsam-s
set -e
cd "$(dirname "$0")/.."
G="flock ${GPU_LOCK:-$HOME/.gpu.lock}"
L=${LOGS:-logs}
mkdir -p "$L" "$SAM_RESULTS"
part=$1; m=$2
w=$WEIGHTS_DIR/$( [ $m = efficientsam-ti ] && echo esam_ti.bin || echo esam_s.bin )

if [ "$part" = baselines ]; then
  for p in fp32 fp16; do $G $PY s1_pytorch.py --model $m --prec $p > $L/s1_${m}_$p.log 2>&1; done
  $PY export_onnx.py --model $m > $L/export_$m.log 2>&1
  $G $PY tools/build_engines_pyapi.py --model $m encoder_fp16 decoder_fp16 > $L/build_$m.log 2>&1
  $G $PY s2_ort.py --model $m --ep cuda > $L/s2_${m}_cuda.log 2>&1
  $G $PY s2_ort.py --model $m --ep trt > $L/s2_${m}_trt.log 2>&1
  $G $PY s3_trt.py --model $m --enc fp16 --dec fp16 > $L/s3_$m.log 2>&1
  $G $PY s4_cuda_kernels.py --model $m --enc fp16 --dec fp16 > $L/s4_$m.log 2>&1
  $G $PY s5_interactive.py --model $m --graph > $L/s6g_$m.log 2>&1
fi

if [ "$part" = purecuda ]; then
  python3 pure_cuda/export_weights.py --ckpt $SAM_MODELS/$(basename $w .bin | sed 's/esam_ti/efficient_sam_vitt/;s/esam_s/efficient_sam_vits/').pt --out $w
  $G $BUILD/sam_bench --weights $w --selftest --profile --iters 30 > $L/bench_$m.json 2> $L/profile_$m.txt
  $G $BUILD_CUBLAS/sam_bench --weights $w --cublas 1 --gemm-bench --iters 30 > $L/bench_cublas_$m.json
  $G $PY pure_cuda/check_layers.py --model $m --weights $w --images 10 \
      --out $SAM_RESULTS/pure_cuda_layers_$m.json > $L/layers_$m.log 2>&1
  SAM_CUDA_LIB=$BUILD/libsamcuda.so $G $PY s7_pure_cuda.py --model $m --weights $w > $L/s7_$m.log 2>&1
  SAM_CUDA_LIB=$BUILD/libsamcuda.so $G $PY s7_pure_cuda.py --model $m --weights $w --no-graphs > $L/s7ng_$m.log 2>&1
  $G $PY s7_pure_cuda.py --model $m --weights $w --cublas --lib $BUILD_CUBLAS/libsamcuda.so > $L/s7cb_$m.log 2>&1
  SAM_CUDA_LIB=$BUILD/libsamcuda.so $G $PY s7_pure_cuda.py --model $m --weights $w --interactive > $L/s7i_$m.log 2>&1
  # ablation: FP16 accumulation inside the flash attention
  SAM_FA_F16ACC=1 $G $BUILD/sam_bench --weights $w --profile --iters 30 > $L/bench_fa16_$m.json 2> $L/profile_fa16_$m.txt
  SAM_CUDA_LIB=$BUILD/libsamcuda.so $G $PY s7_pure_cuda.py --model $m --weights $w --fa-f16acc > $L/s7fa_$m.log 2>&1
  SAM_CUDA_LIB=$BUILD/libsamcuda.so $G $PY s7_pure_cuda.py --model $m --weights $w --interactive --fa-f16acc \
      > $L/s7ifa_$m.log 2>&1
  python3 tools/pc_extras.py $m $L
fi
