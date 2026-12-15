"""Refinement Module (RM).

Projects the frozen foundation-model patch tokens to a small dimension d_p,
upsamples them to the resolution of the Detail Module features, concatenates both,
and maps the result to a segmentation map with two depthwise-separable
blocks followed by a 4x upsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def dw_sep(in_ch):
    """Depthwise-separable block: grouped 3x3 conv -> BN -> ReLU -> 1x1 conv -> BN -> ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(in_ch, in_ch, 1, bias=False),
        nn.BatchNorm2d(in_ch),
        nn.ReLU(inplace=True),
    )


class RefinementModule(nn.Module):
    def __init__(
        self,
        num_classes,
        token_dim=768,
        token_out_dim=4,
        conv_dim=64,
        mid_dim=256,
    ):
        """
        Args:
            num_classes: number of output classes.
            token_dim: channel dimension of the foundation model tokens.
            token_out_dim: projected FM feature size d_p (4 in the paper).
            conv_dim: channel dimension D of the Detail Module features.
            mid_dim: width of the refinement blocks.
        """
        super().__init__()
        # projection p of the FM features
        self.token_proj = nn.Linear(token_dim, token_out_dim)
        self.fuse_reduce = nn.Sequential(
            nn.Conv2d(conv_dim + token_out_dim, mid_dim, 1, bias=False),
            nn.BatchNorm2d(mid_dim),
            nn.ReLU(inplace=True),
        )
        self.block1 = dw_sep(mid_dim)
        self.block2 = dw_sep(mid_dim)
        self.head = nn.Conv2d(mid_dim, num_classes, 1)

    def forward(self, conv_feats, tokens, token_hw):
        """
        Args:
            conv_feats: Detail Module features, (B, D, h', w').
            tokens: FM patch tokens, (B, h_F * w_F, token_dim).
            token_hw: (h_F, w_F), the FM patch grid.
        Returns:
            logits at 4x the Detail Module resolution, (B, num_classes, 4h', 4w').
        """
        B, _, H, W = conv_feats.shape
        t = self.token_proj(tokens)  # (B, h_F*w_F, d_p)
        t = t.permute(0, 2, 1).reshape(B, -1, token_hw[0], token_hw[1])
        t = F.interpolate(t, size=(H, W), mode="bilinear", align_corners=False)
        x = torch.cat([conv_feats, t], dim=1)
        x = self.fuse_reduce(x)
        x = self.block1(x)
        x = self.block2(x)
        x = F.interpolate(x, size=(H * 4, W * 4), mode="bilinear", align_corners=False)
        return self.head(x)
