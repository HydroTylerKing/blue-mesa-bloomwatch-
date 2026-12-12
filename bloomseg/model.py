"""SAM2 wrapped as a single-class segmenter for fixed-size tiles.

Each tile is prompted with a box covering the whole tile, so SAM2 returns
"everything in this tile that is bloom". Fine-tuning trains the prompt
encoder and mask decoder; the Hiera image encoder stays frozen unless asked.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

SAM_SIZE = 1024
MODEL_CFGS = {
    "tiny": "configs/sam2.1/sam2.1_hiera_t.yaml",
    "small": "configs/sam2.1/sam2.1_hiera_s.yaml",
    "base_plus": "configs/sam2.1/sam2.1_hiera_b+.yaml",
    "large": "configs/sam2.1/sam2.1_hiera_l.yaml",
}
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BloomSAM(nn.Module):
    def __init__(self, sam2_model, train_encoder: bool = False):
        super().__init__()
        self.sam = sam2_model
        self.train_encoder = train_encoder
        for p in self.sam.parameters():
            p.requires_grad = False
        for m in (self.sam.sam_mask_decoder, self.sam.sam_prompt_encoder):
            for p in m.parameters():
                p.requires_grad = True
        if train_encoder:
            for p in self.sam.image_encoder.parameters():
                p.requires_grad = True

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @staticmethod
    def preprocess(images_uint8: torch.Tensor) -> torch.Tensor:
        """Bx3xHxW uint8 -> normalized Bx3x1024x1024 float."""
        x = images_uint8.float() / 255.0
        if x.shape[-1] != SAM_SIZE or x.shape[-2] != SAM_SIZE:
            x = F.interpolate(x, size=(SAM_SIZE, SAM_SIZE), mode="bilinear", align_corners=False)
        return (x - _MEAN.to(x.device)) / _STD.to(x.device)

    def encode(self, images_uint8: torch.Tensor):
        """Image encoder: returns [high_res_0, high_res_1, image_embed]."""
        B = images_uint8.shape[0]
        x = self.preprocess(images_uint8)
        with torch.set_grad_enabled(self.train_encoder and self.training):
            backbone_out = self.sam.forward_image(x)
            _, vision_feats, _, feat_sizes = self.sam._prepare_backbone_features(backbone_out)
            if self.sam.directly_add_no_mem_embed:
                vision_feats[-1] = vision_feats[-1] + self.sam.no_mem_embed
            return [f.permute(1, 2, 0).reshape(B, -1, *s) for f, s in zip(vision_feats, feat_sizes)]

    def forward(self, images_uint8: torch.Tensor) -> torch.Tensor:
        """Return bloom logits at the input tile resolution (Bx1xHxW)."""
        _, _, H, W = images_uint8.shape
        return self.decode(self.encode(images_uint8), (H, W))

    def decode(self, feats, out_hw) -> torch.Tensor:
        """Prompt encoder + mask decoder on precomputed encoder features."""
        feats = [f.float() for f in feats]
        image_embed, high_res = feats[-1], feats[:-1]
        B = image_embed.shape[0]
        H, W = out_hw
        x = image_embed

        # Whole-tile box prompt (box corners use point labels 2 and 3).
        box = torch.tensor([[0, 0], [SAM_SIZE - 1, SAM_SIZE - 1]], dtype=torch.float, device=x.device)
        coords = box.unsqueeze(0).expand(B, -1, -1)
        labels = torch.tensor([[2, 3]], dtype=torch.int, device=x.device).expand(B, -1)
        sparse, dense = self.sam.sam_prompt_encoder(points=(coords, labels), boxes=None, masks=None)

        low_res, _, _, _ = self.sam.sam_mask_decoder(
            image_embeddings=image_embed,
            image_pe=self.sam.sam_prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=False,
            repeat_image=False,
            high_res_features=high_res,
        )
        return F.interpolate(low_res, size=(H, W), mode="bilinear", align_corners=False)


def build(size: str = "small", checkpoint: str | None = None, device="cpu",
          train_encoder: bool = False, finetuned: str | None = None) -> BloomSAM:
    """Build SAM2 from a Meta checkpoint, optionally loading fine-tuned weights."""
    from sam2.build_sam import build_sam2

    sam = build_sam2(MODEL_CFGS[size], ckpt_path=checkpoint, device=str(device), mode="eval")
    model = BloomSAM(sam, train_encoder=train_encoder).to(device)
    if finetuned:
        state = torch.load(finetuned, map_location=device)
        model.load_state_dict(state["model"], strict=False)
    return model


def masked_loss(logits, target, ignore_index: int = 255, pos_weight: float = 1.0):
    """BCE + soft Dice, skipping pixels marked ``ignore_index``."""
    valid = (target != ignore_index).float()
    t = (target == 1).float()
    bce = F.binary_cross_entropy_with_logits(
        logits, t, reduction="none",
        pos_weight=torch.tensor(pos_weight, device=logits.device))
    bce = (bce * valid).sum() / valid.sum().clamp(min=1)
    p = torch.sigmoid(logits) * valid
    inter = (p * t).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + (t * valid).sum() + 1)
    return bce + dice
