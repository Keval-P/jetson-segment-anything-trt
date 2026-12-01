"""PyTorch side of every model: an encoder module and a decoder module with plain tensor inputs and outputs.

The same two modules are timed in step 1 and exported to ONNX for steps 2-6, so every runtime runs the same
graph. They call the original sub-modules exactly as the official predictors do (checked by tools/check_parity.py
against SAM2ImagePredictor and EfficientSam.forward).

Encoder:  image [1,3,1024,1024] (normalised)  ->  SAM 2: image_embed [1,256,64,64], feat_s0 [1,32,256,256],
                                                  feat_s1 [1,64,128,128];  EfficientSAM: image_embed [1,256,64,64]
Decoder:  B prompts for one image  ->  mask logits [B,1,256,256], score [B,1]
          SAM 2 inputs: point_coords [B,N,2], point_labels [B,N], mask_input [B,1,256,256], has_mask [B],
                        single_mask [B]
          EfficientSAM inputs: point_coords [B,6,2], point_labels [B,6]
Mask choice is inside the decoder so a runtime only has to upscale one mask per prompt:
- SAM 2, single_mask = 0 (one click): best of the three multimask outputs by predicted IoU (multimask_output=True).
- SAM 2, single_mask = 1 (box, several clicks): token-0 mask, falling back to the best multimask output when its
  stability score is below 0.98 (multimask_output=False with dynamic_multimask_via_stability, the predictor default).
- EfficientSAM: best of its three outputs by predicted IoU (what the official example does for every prompt).
"""
import sys

import torch
import torch.nn as nn

import common as C


class Sam2Encoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.sizes = [(256, 256), (128, 128), (64, 64)]

    def forward(self, x):
        out = self.m.forward_image(x)
        _, vision_feats, _, _ = self.m._prepare_backbone_features(out)
        vision_feats[-1] = vision_feats[-1] + self.m.no_mem_embed
        feats = [f.permute(1, 2, 0).reshape(1, -1, h, w) for f, (h, w) in zip(vision_feats, self.sizes)]
        return feats[2], feats[0], feats[1]


class Sam2Decoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.pe_enc = m.sam_prompt_encoder
        self.dec = m.sam_mask_decoder
        self.register_buffer("dense_pe", m.sam_prompt_encoder.get_dense_pe().detach().clone(), persistent=False)
        self.thresh = float(m.sam_mask_decoder.dynamic_multimask_stability_thresh)

    def forward(self, image_embed, feat_s0, feat_s1, point_coords, point_labels, mask_input, has_mask, single_mask):
        b = point_coords.shape[0]
        sparse = self.pe_enc._embed_points(point_coords, point_labels, pad=False)
        no_mask = self.pe_enc.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(b, -1, 64, 64)
        dense = torch.where(has_mask.reshape(b, 1, 1, 1) > 0, self.pe_enc.mask_downscaling(mask_input), no_mask)
        masks, iou, _, _ = self.dec.predict_masks(
            image_embeddings=image_embed.expand(b, -1, -1, -1), image_pe=self.dense_pe,
            sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense, repeat_image=False,
            high_res_features=[feat_s0.expand(b, -1, -1, -1), feat_s1.expand(b, -1, -1, -1)])
        # best multimask output (tokens 1..3)
        best = torch.argmax(iou[:, 1:], dim=1, keepdim=True)                      # [B,1]
        multi_mask = torch.gather(masks[:, 1:], 1, best[:, :, None, None].expand(b, 1, 256, 256))
        multi_iou = torch.gather(iou[:, 1:], 1, best)
        # single-mask output with the stability fallback
        stab = self.dec._get_stability_scores(masks[:, 0:1])                      # [B,1]
        stable = (stab >= self.thresh)
        single = torch.where(stable[:, :, None, None], masks[:, 0:1], multi_mask)
        single_iou = torch.where(stable, iou[:, 0:1], multi_iou)
        use_single = single_mask.reshape(b, 1) > 0
        mask = torch.where(use_single[:, :, None, None], single, multi_mask)
        score = torch.where(use_single, single_iou, multi_iou)
        return mask, score


class EsamEncoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.enc = m.image_encoder

    def forward(self, x):
        return self.enc(x)


class EsamDecoder(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.pe_enc = m.prompt_encoder
        self.dec = m.mask_decoder
        self.register_buffer("dense_pe", m.prompt_encoder.get_dense_pe().detach().clone(), persistent=False)

    def forward(self, image_embed, point_coords, point_labels):
        b = point_coords.shape[0]
        # the official model maps padding points to -1 after rescaling; pack_prompt already did that
        sparse = self.pe_enc(point_coords, point_labels)
        masks, iou = self.dec.predict_masks(image_embed.expand(b, -1, -1, -1), self.dense_pe, sparse)
        masks, iou = masks[:, 1:], iou[:, 1:]
        best = torch.argmax(iou, dim=1, keepdim=True)
        mask = torch.gather(masks, 1, best[:, :, None, None].expand(b, 1, 256, 256))
        return mask, torch.gather(iou, 1, best)


DEC_INPUTS = {
    "sam2": ["image_embed", "feat_s0", "feat_s1", "point_coords", "point_labels", "mask_input", "has_mask",
             "single_mask"],
    "esam": ["image_embed", "point_coords", "point_labels"],
}
ENC_OUTPUTS = {"sam2": ["image_embed", "feat_s0", "feat_s1"], "esam": ["image_embed"]}


def load_full(name, device="cuda"):
    """The original model object (SAM2Base or EfficientSam), FP32, eval mode."""
    spec = C.MODELS[name]
    if spec["family"] == "sam2":
        from sam2.build_sam import build_sam2
        return build_sam2(spec["cfg"], str(C.MODELS_DIR / spec["ckpt"]), device=device).eval()
    sys.path.insert(0, str(C.THIRD / "EfficientSAM"))
    from efficient_sam.efficient_sam import build_efficient_sam
    m = build_efficient_sam(spec["dim"], spec["heads"], checkpoint=str(C.MODELS_DIR / spec["ckpt"]))
    return m.to(device).eval()


def load(name, device="cuda"):
    """(encoder module, decoder module, family) for a model name from common.MODELS."""
    fam = C.MODELS[name]["family"]
    m = load_full(name, device)
    if fam == "sam2":
        return Sam2Encoder(m).eval(), Sam2Decoder(m).eval(), fam
    return EsamEncoder(m).eval(), EsamDecoder(m).eval(), fam


def decoder_inputs(fam, feats, coords, labels, mask_input=None, single_mask=None):
    """Positional decoder inputs as torch tensors. coords [B,N,2], labels [B,N] (float32, already packed)."""
    dev = feats[0].device
    coords = torch.as_tensor(coords, device=dev)
    labels = torch.as_tensor(labels, device=dev)
    b = coords.shape[0]
    if fam == "esam":
        return [feats[0], coords, labels]
    if mask_input is None:
        mask_input = torch.zeros(b, 1, 256, 256, device=dev)
        has = torch.zeros(b, device=dev)
    else:
        has = torch.ones(b, device=dev)
    sm = torch.as_tensor(single_mask, dtype=torch.float32, device=dev).reshape(b)
    return [feats[0], feats[1], feats[2], coords, labels, mask_input, has, sm]
