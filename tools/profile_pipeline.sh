#!/bin/bash
# GPU kernel breakdown of the step-4 pipeline (TensorRT FP16 + CUDA kernels) on 10 images, 1 repetition,
# with Nsight Systems, and the per-layer profile of the encoder engine with trtexec.
# Writes results/profile/<model>_kernels.csv (nsys cuda_gpu_kern_sum) and <model>_nvtx-free summary,
# and results/profile/<model>_encoder_layers.json (trtexec --exportProfile).
# Usage: tools/profile_pipeline.sh sam2.1-small
cd "$(dirname "$0")/.."
m=$1
mkdir -p results/profile
out=results/profile/$m
RESULTS_FILE=profile_runs.jsonl REPEATS=1 flock ~/.gpu.lock nsys profile -t cuda -o /tmp/prof_$m -f true \
  venv/bin/python s4_cuda_kernels.py --model $m --limit 10 > ${out}_run.txt 2>&1
nsys stats -q -r cuda_gpu_kern_sum -f csv -o $out /tmp/prof_$m.nsys-rep > /dev/null
mv ${out}_cuda_gpu_kern_sum.csv ${out}_kernels.csv
rm -f /tmp/prof_$m.nsys-rep /tmp/prof_$m.sqlite
flock ~/.gpu.lock trtexec --loadEngine=engines/$m/encoder_fp16.engine --iterations=20 --warmUp=500 \
  --exportProfile=${out}_encoder_layers.json --separateProfileRun > ${out}_encoder_trtexec.txt 2>&1
echo "$out"
