"""One-off: the first engine_builds.jsonl records from build_engines.sh timed the wait for the GPU lock as well.
Replaces build_s of the trtexec builds by trtexec's own "Engine built in" time from logs/build_<model>_<engine>.log.
The superseded values are kept in results/dropped_rows.jsonl."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
p = ROOT / "results" / "engine_builds.jsonl"
rows = [json.loads(l) for l in open(p)]
dropped = []
for r in rows:
    if r["engine"] in ("encoder_fp16", "encoder_fp32", "decoder_fp16", "decoder_fp32") and "build_s_source" not in r:
        log = ROOT / "logs" / f"build_{r['model']}_{r['engine']}.log"
        m = re.search(r"Engine built in ([0-9.]+) sec", log.read_text())
        if m:
            dropped.append({"file": "engine_builds.jsonl", "row": dict(r),
                            "reason": "build_s included the time spent waiting for the shared GPU lock"})
            r["build_s"] = round(float(m.group(1)), 1)
            r["build_s_source"] = "trtexec log"
p.write_text("".join(json.dumps(r) + "\n" for r in rows))
with open(ROOT / "results" / "dropped_rows.jsonl", "a") as f:
    for d in dropped:
        f.write(json.dumps(d) + "\n")
print(len(dropped), "build times replaced")
