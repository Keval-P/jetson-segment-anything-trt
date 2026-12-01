"""Groups the per-layer TensorRT encoder profile (trtexec --exportProfile) into kinds of work and writes
results/profile/summary.md. Usage: python tools/summarize_profile.py sam2.1-small efficientsam-s"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

P = Path(__file__).resolve().parent.parent / "results" / "profile"
# matched in this order on the lower-cased layer name; Myelin names fused ops by their parts
# (Tran = transpose, Resh = reshape, Slic = slice, Mean+Sub = layer norm, Fc = linear, ...)
KINDS = [("attention (fused MHA)", r"mha|softmax|attention"),
         ("linear / matrix multiply", r"matmul|_fc_|fc_myl|gemm|linear"),
         ("layer norm", r"meansub|mean.*sub|layernorm|normaliz"),
         ("layout: transpose / reshape / slice / window partition", r"tran|resh|slic|move|reformat|copy|shuffle|concat|pad|gtr|repl"),
         ("resize (position-embedding interpolation)", r"resize"),
         ("convolution / pooling", r"conv|pool"),
         ("pointwise (GELU, add, ...)", r"gelu|add|mul|erf|pointwise|elementwise|activation|sigmoid")]


def main():
    out = []
    for m in sys.argv[1:]:
        prof = json.loads((P / f"{m}_encoder_layers.json").read_text())
        layers = [l for l in prof if "name" in l]
        tot = sum(l["averageMs"] for l in layers)
        g = defaultdict(float)
        for l in layers:
            name = l["name"].lower()
            for k, rx in KINDS:
                if re.search(rx, name):
                    g[k] += l["averageMs"]
                    break
            else:
                g["other"] += l["averageMs"]
        out.append(f"\n### {m}: encoder engine, FP16, {tot:.1f} ms per image (sum of {len(layers)} layers)\n")
        out.append("| Kind of layer | ms | Share |")
        out.append("|---|---|---|")
        for k, v in sorted(g.items(), key=lambda x: -x[1]):
            out.append(f"| {k} | {v:.2f} | {100 * v / tot:.0f} % |")
    (P / "summary.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
