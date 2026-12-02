"""Collects the stand-alone pure CUDA benchmark output (sam_bench: timings, self-test, per-op profile, GEMM
ablation) into $SAM_RESULTS/pure_cuda_bench_<model>.json.
Usage: python tools/pc_extras.py <model> <log dir>"""
import json
import os
import sys
from pathlib import Path

m, logs = sys.argv[1], Path(sys.argv[2])
out = {"model": m}
out["sam_bench"] = json.loads((logs / f"bench_{m}.json").read_text().strip().splitlines()[-1])
out["sam_bench_cublas"] = json.loads((logs / f"bench_cublas_{m}.json").read_text().strip().splitlines()[-1])
prof = {}
for line in (logs / f"profile_{m}.txt").read_text().splitlines():
    k, v = line.split()
    prof[k] = round(float(v), 4)
out["profile_ms"] = prof
fa16 = logs / f"bench_fa16_{m}.json"
if fa16.exists() and fa16.stat().st_size:
    out["sam_bench_fa16"] = json.loads(fa16.read_text().strip().splitlines()[-1])
    out["profile_fa16_ms"] = {k: round(float(v), 4) for k, v in
                              (line.split() for line in (logs / f"profile_fa16_{m}.txt").read_text().splitlines())}
res = Path(os.environ["SAM_RESULTS"])
(res / f"pure_cuda_bench_{m}.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out)[:400])
