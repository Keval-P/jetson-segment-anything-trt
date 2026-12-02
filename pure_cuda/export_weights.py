"""Converts an EfficientSAM checkpoint (ViT-Ti or ViT-S) into the flat weight file the pure CUDA engine loads.

  python pure_cuda/export_weights.py --ckpt models/efficient_sam_vitt.pt --out esam_ti.bin

Runs on the CPU with plain PyTorch (only torch.load and two constant computations). Layout, little endian:
  header   64 x int32: magic "ESAM", version, dim, depth, heads, mlp_hidden, n_tensors, then zeros
  table    n_tensors x 96 bytes: name (64 bytes, NUL padded), dtype (0 = f32, 1 = f16), ndim, shape[4],
           byte offset (int64) from the start of the file
  data     every tensor 256-byte aligned
Matrices that go through the tensor-core GEMM are stored as FP16 in [N, K] order (one output row = K contiguous
inputs, the nn.Linear layout); everything else (biases, norms, token-side decoder weights, embeddings) as FP32.

Rearrangements done here so the kernels can read the weights directly:
- patch embedding conv [D,3,16,16] -> [D, 768], K ordered (channel, ky, kx), the order the pre-processing kernel
  writes each 16x16 patch in.
- the absolute position embedding (14x14 + cls token in the checkpoint) is resized to 64x64 with the same bicubic
  F.interpolate call the model makes on every forward, once, here.
- neck 3x3 conv [256,256,3,3] -> [256, 2304], K ordered (ky, kx, ci) to match the im2col of the token-major map.
- the dense positional encoding of the prompt encoder (64x64 grid) is precomputed, token-major [4096, 256].
- decoder: the key projection of token->image attention and the query projection of image->token attention read
  the same input (keys + key_pe), so they are concatenated into one [256, 256] matrix ("kq").
- transposed convs [Ci, Co, 2, 2] -> [4*Co, Ci] with row n = (dy*2 + dx) * Co + co, a GEMM whose epilogue scatters
  every row of 4*Co outputs into the 2x2 block of the upscaled map.
"""
import argparse
import math
import struct

import numpy as np
import torch
import torch.nn.functional as F

MAGIC = 0x4D415345  # "ESAM"


class Writer:
    def __init__(self):
        self.items = []

    def add(self, name, t, dtype):
        a = t.detach().float().cpu().numpy() if isinstance(t, torch.Tensor) else np.asarray(t, np.float32)
        a = np.ascontiguousarray(a.astype(np.float16 if dtype == 1 else np.float32))
        assert len(name) < 64 and a.ndim <= 4, name
        self.items.append((name, dtype, a))

    def f32(self, name, t):
        self.add(name, t, 0)

    def f16(self, name, t):
        self.add(name, t, 1)

    def save(self, path, hdr):
        n = len(self.items)
        off = 256 + 96 * n
        table, blobs = [], []
        for name, dt, a in self.items:
            off = (off + 255) // 256 * 256
            shape = list(a.shape) + [1] * (4 - a.ndim)
            table.append(struct.pack("<64sii4iq", name.encode(), dt, a.ndim, *shape, off))
            blobs.append((off, a.tobytes()))
            off += a.nbytes
        h = np.zeros(64, np.int32)
        h[: len(hdr) + 1] = [*hdr, n]
        with open(path, "wb") as f:
            f.write(h.tobytes())
            for t in table:
                f.write(t)
            for o, b in blobs:
                f.write(b"\0" * (o - f.tell()))
                f.write(b)
        return off


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sd = torch.load(a.ckpt, map_location="cpu")["model"]
    sd = {k: v.float() for k, v in sd.items()}
    W = Writer()
    # ---------------------------------------------------------------- image encoder
    pw = sd["image_encoder.patch_embed.proj.weight"]            # [D, 3, 16, 16]
    dim = pw.shape[0]
    depth = len({k.split(".")[2] for k in sd if k.startswith("image_encoder.blocks.")})
    heads = {192: 3, 384: 6}[dim]
    mlp = sd["image_encoder.blocks.0.mlp.fc1.weight"].shape[0]
    W.f16("enc.patch.w", pw.reshape(dim, -1))
    W.f32("enc.patch.b", sd["image_encoder.patch_embed.proj.bias"])
    pos = sd["image_encoder.pos_embed"][:, 1:]                  # drop the cls position
    size = int(math.sqrt(pos.shape[1]))
    pos = F.interpolate(pos.reshape(1, size, size, dim).permute(0, 3, 1, 2), size=(64, 64), mode="bicubic",
                        align_corners=False).permute(0, 2, 3, 1).reshape(4096, dim)
    W.f32("enc.pos", pos)
    for i in range(depth):
        p = f"image_encoder.blocks.{i}."
        for n in ("norm1", "norm2"):
            W.f32(f"enc.{i}.{n}.w", sd[p + n + ".weight"])
            W.f32(f"enc.{i}.{n}.b", sd[p + n + ".bias"])
        W.f16(f"enc.{i}.qkv.w", sd[p + "attn.qkv.weight"])
        W.f32(f"enc.{i}.qkv.b", sd[p + "attn.qkv.bias"])
        W.f16(f"enc.{i}.proj.w", sd[p + "attn.proj.weight"])
        W.f32(f"enc.{i}.proj.b", sd[p + "attn.proj.bias"])
        W.f16(f"enc.{i}.fc1.w", sd[p + "mlp.fc1.weight"])
        W.f32(f"enc.{i}.fc1.b", sd[p + "mlp.fc1.bias"])
        W.f16(f"enc.{i}.fc2.w", sd[p + "mlp.fc2.weight"])
        W.f32(f"enc.{i}.fc2.b", sd[p + "mlp.fc2.bias"])
    W.f16("enc.neck0.w", sd["image_encoder.neck.0.weight"].reshape(256, dim))
    W.f32("enc.neck1.w", sd["image_encoder.neck.1.weight"])
    W.f32("enc.neck1.b", sd["image_encoder.neck.1.bias"])
    W.f16("enc.neck2.w", sd["image_encoder.neck.2.weight"].permute(0, 2, 3, 1).reshape(256, 9 * 256))
    W.f32("enc.neck3.w", sd["image_encoder.neck.3.weight"])
    W.f32("enc.neck3.b", sd["image_encoder.neck.3.bias"])
    # ---------------------------------------------------------------- prompt encoder
    pe = "prompt_encoder."
    G = sd[pe + "pe_layer.positional_encoding_gaussian_matrix"]  # [2, 128]
    W.f32("pe.gauss", G)
    grid = (torch.arange(64, dtype=torch.float32) + 0.5) / 64
    yy, xx = torch.meshgrid(grid, grid, indexing="ij")
    c = torch.stack([xx, yy], -1) * 2 - 1
    c = 2 * np.pi * (c @ G)
    W.f32("pe.dense", torch.cat([torch.sin(c), torch.cos(c)], -1).reshape(4096, 256))
    for n in ("invalid_points", "point_embeddings", "bbox_top_left_embeddings", "bbox_bottom_right_embeddings"):
        W.f32("pe." + n, sd[pe + n + ".weight"].reshape(256))
    # ---------------------------------------------------------------- mask decoder
    md = "mask_decoder."
    W.f32("dec.tokens", torch.cat([sd[md + "iou_token.weight"], sd[md + "mask_tokens.weight"]], 0))  # [5, 256]
    tr = md + "transformer."

    def attn(prefix, name, kind):
        """kind: which projections run on the token side (f32) and which on the image side (f16 GEMM)."""
        for proj in ("q_proj", "k_proj", "v_proj", "out_proj"):
            w, b = sd[prefix + proj + ".weight"], sd[prefix + proj + ".bias"]
            if proj in kind:
                W.f16(f"{name}.{proj}.w", w)
            else:
                W.f32(f"{name}.{proj}.w", w)
            W.f32(f"{name}.{proj}.b", b)

    def norm(prefix, name):
        W.f32(name + ".w", sd[prefix + ".weight"])
        W.f32(name + ".b", sd[prefix + ".bias"])

    n_layers = len({k.split(".")[3] for k in sd if k.startswith(tr + "layers.")})
    for l in range(n_layers):
        p = f"{tr}layers.{l}."
        attn(p + "self_attn.", f"dec.{l}.sa", ())
        norm(p + "norm1", f"dec.{l}.norm1")
        attn(p + "cross_attn_token_to_image.", f"dec.{l}.t2i", ("v_proj",))
        norm(p + "norm2", f"dec.{l}.norm2")
        W.f32(f"dec.{l}.mlp.fc1.w", sd[p + "mlp.layers.0.0.weight"])
        W.f32(f"dec.{l}.mlp.fc1.b", sd[p + "mlp.layers.0.0.bias"])
        W.f32(f"dec.{l}.mlp.fc2.w", sd[p + "mlp.fc.weight"])
        W.f32(f"dec.{l}.mlp.fc2.b", sd[p + "mlp.fc.bias"])
        norm(p + "norm3", f"dec.{l}.norm3")
        attn(p + "cross_attn_image_to_token.", f"dec.{l}.i2t", ("out_proj",))
        norm(p + "norm4", f"dec.{l}.norm4")
        t2i, i2t = p + "cross_attn_token_to_image.", p + "cross_attn_image_to_token."
        W.f16(f"dec.{l}.kq.w", torch.cat([sd[t2i + "k_proj.weight"], sd[i2t + "q_proj.weight"]], 0))
        W.f32(f"dec.{l}.kq.b", torch.cat([sd[t2i + "k_proj.bias"], sd[i2t + "q_proj.bias"]], 0))
    attn(tr + "final_attn_token_to_image.", "dec.final", ("k_proj", "v_proj"))
    norm(tr + "norm_final_attn", "dec.norm_final")
    ups = [k for k in sd if k.startswith(md + "final_output_upscaling_layers.") and k.endswith(".0.weight")]
    for i in range(len(ups)):
        p = f"{md}final_output_upscaling_layers.{i}."
        w = sd[p + "0.weight"]                                     # [Ci, Co, 2, 2]
        ci, co = w.shape[:2]
        W.f16(f"dec.up{i}.w", w.permute(2, 3, 1, 0).reshape(4 * co, ci))
        W.f32(f"dec.up{i}.b", sd[p + "0.bias"])
        if p + "1.weight" in sd:                                    # GroupNorm(1, Co)
            W.f32(f"dec.up{i}.gn.w", sd[p + "1.weight"])
            W.f32(f"dec.up{i}.gn.b", sd[p + "1.bias"])
    for t in range(4):
        p = f"{md}output_hypernetworks_mlps.{t}."
        for j in range(2):
            W.f32(f"dec.hyper{t}.l{j}.w", sd[p + f"layers.{j}.0.weight"])
            W.f32(f"dec.hyper{t}.l{j}.b", sd[p + f"layers.{j}.0.bias"])
        W.f32(f"dec.hyper{t}.fc.w", sd[p + "fc.weight"])
        W.f32(f"dec.hyper{t}.fc.b", sd[p + "fc.bias"])
    p = md + "iou_prediction_head."
    for j in range(2):
        W.f32(f"dec.iou.l{j}.w", sd[p + f"layers.{j}.0.weight"])
        W.f32(f"dec.iou.l{j}.b", sd[p + f"layers.{j}.0.bias"])
    W.f32("dec.iou.fc.w", sd[p + "fc.weight"])
    W.f32("dec.iou.fc.b", sd[p + "fc.bias"])
    size = W.save(a.out, [MAGIC, 1, dim, depth, heads, mlp])
    print(f"{a.out}: {len(W.items)} tensors, {size / 1e6:.1f} MB, dim {dim}, depth {depth}, heads {heads}")


if __name__ == "__main__":
    main()
