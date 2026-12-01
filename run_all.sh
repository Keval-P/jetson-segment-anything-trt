#!/bin/bash
# Runs the whole ladder for every model and writes results/results.jsonl and results/tables.md.
# Prerequisites: s0_prepare_models.sh (code, weights, venv), then venv/bin/python s0_prepare_data.py (COCO subset).
# Every GPU job holds ~/.gpu.lock, so it never overlaps another heavy job on the board.
# Each timed configuration is repeated REPEATS times (default 3); the tables show the median.
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
PY=${PY:-venv/bin/python}
G="flock $HOME/.gpu.lock"
MODELS=${MODELS:-"sam2.1-tiny sam2.1-small efficientsam-ti efficientsam-s"}
mkdir -p results logs

$G $PY tools/check_parity.py > logs/parity.log 2>&1
for m in $MODELS; do
  # 1. PyTorch (FP32 first: its masks are the reference for every later step)
  for p in fp32 fp16; do $G $PY s1_pytorch.py --model $m --prec $p > logs/s1_${m}_$p.log 2>&1; done
  # ONNX export and TensorRT engines: FP16 / FP32, INT8 by TensorRT calibration, INT8 by ModelOpt Q/DQ
  $G $PY export_onnx.py --model $m > logs/export_$m.log 2>&1
  ./build_engines.sh $m encoder_fp16 decoder_fp16 decoder_fp32
  $G $PY quantize_int8.py --model $m > logs/quant_$m.log 2>&1
  $G $PY quantize_int8_qdq.py --model $m > logs/qdq_$m.log 2>&1
  # 2. ONNX Runtime: CUDA EP (FP32), TensorRT EP (FP16), TensorRT EP with layer norms in FP32
  $G $PY s2_ort.py --model $m --ep cuda > logs/s2_${m}_cuda.log 2>&1
  $G $PY s2_ort.py --model $m --ep trt > logs/s2_${m}_trt.log 2>&1
  $G $PY s2_ort.py --model $m --ep trt --ln-fp32 > logs/s2_${m}_trt_lnfp32.log 2>&1
  # 3. TensorRT engines with PyTorch pre/post
  for e in "fp16 fp32" "fp16 fp16" "int8 fp16" "int8qdq fp16"; do set -- $e
    $G $PY s3_trt.py --model $m --enc $1 --dec $2 > logs/s3_${m}_$1_$2.log 2>&1; done
  # 4. custom CUDA pre/post, no PyTorch
  for e in "fp16 fp16" "int8 fp16" "int8qdq fp16"; do set -- $e
    $G $PY s4_cuda_kernels.py --model $m --enc $1 --dec $2 > logs/s4_${m}_$1_$2.log 2>&1; done
  # 5. interactive clicks with the cached embedding;  6. the same as CUDA graphs, and batched prompts
  $G $PY s5_interactive.py --model $m > logs/s5_$m.log 2>&1
  $G $PY s5_interactive.py --model $m --graph > logs/s6g_$m.log 2>&1
  $G $PY s6_batch.py --model $m > logs/s6b_$m.log 2>&1
done
$G $PY tools/check_kernels.py > logs/check_kernels.log 2>&1
$G $PY tools/make_images.py > logs/images.log 2>&1
for m in sam2.1-small efficientsam-s; do tools/profile_pipeline.sh $m > logs/profile_$m.log 2>&1; done
$PY tools/summarize_profile.py sam2.1-small efficientsam-s > /dev/null
$PY report.py > /dev/null
echo ALL_DONE
