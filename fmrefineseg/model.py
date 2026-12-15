"""FM + DM + RM: a frozen Foundation Model enhanced with the Detail Module and
Refinement Module for semantic segmentation."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .detail_module import DetailModule
from .refinement_module import RefinementModule

BACKBONES = {
    "dinov3_vits16": (384, 11),
    "dinov3_vitb16": (768, 11),
    "dinov3_vitl16": (1024, 23),
}


def select_rgb(x):
    """Extract the RGB bands that are passed to the RGB-only foundation model.

    - 13 bands Sentinel-2 has BGR order, so we reverse it to RGB: B4, B3, B2.
    - other multispectral inputs are expected to store R, G, B as the first three bands.
    """
    if x.shape[1] == 13:
        return x[:, 1:4].flip(1)
    if x.shape[1] > 3:
        return x[:, 0:3]
    return x


class FMRefineSeg(nn.Module):
    def __init__(
        self,
        num_classes,
        in_chans=3,
        backbone="dinov3_vitb16",
        hub_repo="facebookresearch/dinov3",
        hub_source="github",
        weights=None,
        patch_size=16,
        token_out_dim=4,
        dm_dim=64,
    ):
        """
        Args:
            num_classes: number of segmentation classes.
            in_chans: number of input bands; all of them go to the Detail Module.
            backbone: DINOv3 hub entry point, e.g. "dinov3_vitb16".
            hub_repo / hub_source: torch.hub.load repo and source
                ("github" or "local" for a local clone of the DINOv3 repo).
            weights: path or URL of the backbone weights (required; DINOv3
                weights are distributed through signed URLs, see the DINOv3 repo).
        """
        super().__init__()
        if weights is None:
            raise ValueError("weights: give the path or URL of the DINOv3 weights")
        embed_dim, self.layer = BACKBONES[backbone]
        self.patch_size = patch_size

        self.backbone = torch.hub.load(
            hub_repo, backbone, source=hub_source, weights=weights
        )

        # freeze backbone
        self.backbone.eval()
        for p in self.backbone.parameters():
            p.requires_grad = False

        self.detail_module = DetailModule(in_chans, out_dim=dm_dim)
        self.refinement_module = RefinementModule(
            num_classes,
            token_dim=embed_dim,
            token_out_dim=token_out_dim,
            conv_dim=dm_dim,
        )

    def train(self, mode=True):
        # the foundation model always stays frozen in eval mode
        super().train(mode)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def get_fm_features(self, x_rgb):
        h, w = x_rgb.shape[-2:]
        # the backbone needs a multiple of the patch size (e.g. 500 -> 512)
        h_new = math.ceil(h / self.patch_size) * self.patch_size
        w_new = math.ceil(w / self.patch_size) * self.patch_size
        if (h_new, w_new) != (h, w):
            x_rgb = F.interpolate(
                x_rgb, size=(h_new, w_new), mode="bilinear", align_corners=True
            )
        tokens = self.backbone.get_intermediate_layers(x_rgb, n=[self.layer])[0]
        return tokens, (h_new // self.patch_size, w_new // self.patch_size)

    def forward(self, x):
        """x: (B, C, H, W) image with all available bands. Returns (B, num_classes, H, W) logits."""
        tokens, token_hw = self.get_fm_features(select_rgb(x))
        f_dm = self.detail_module(x)
        logits = self.refinement_module(f_dm, tokens, token_hw)
        if logits.shape[-2:] != x.shape[-2:]:  # input size not divisible by 4
            logits = F.interpolate(
                logits, size=x.shape[-2:], mode="bilinear", align_corners=False
            )
        return logits

    def trainable_state_dict(self):
        """State dict without the frozen backbone (what gets saved in checkpoints)."""
        return {
            k: v for k, v in self.state_dict().items() if not k.startswith("backbone.")
        }

    def load_trainable(self, path):
        """Load the DM and RM weights from a checkpoint saved by train.py.

        The frozen backbone is not stored in checkpoints and keeps the weights
        it was built with.
        """
        state = torch.load(path, map_location="cpu", weights_only=False)
        state = state.get("model", state)
        missing, unexpected = self.load_state_dict(state, strict=False)
        missing = [k for k in missing if not k.startswith("backbone.")]
        if missing or unexpected:
            raise RuntimeError(
                f"checkpoint mismatch: missing {missing}, unexpected {unexpected}"
            )
