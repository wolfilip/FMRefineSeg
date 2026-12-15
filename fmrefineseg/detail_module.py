"""Detail Module (DM).

A lightweight convolutional encoder that extracts dense, high-frequency (and, for
multispectral inputs, spectral) information directly from the input image. It
consists of an input 3x3 convolution followed by two stages, each made of an
EncBlock (two GroupNorm->SiLU->Conv3x3 sub-blocks) and a stride-2
convolution, so the output is at 1/4 of the input resolution.
"""

import torch.nn as nn


class EncBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size=3,
        norm_kwargs={},
        pad_mode="zeros",
        norm_fn=None,
        activation_fn=nn.SiLU,
        use_conv_shortcut=False,
        bias=True,
        residual=False,
    ):
        super().__init__()
        self.use_conv_shortcut = use_conv_shortcut
        self.norm1 = norm_fn(**norm_kwargs)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=pad_mode,
            bias=bias,
        )
        self.norm2 = norm_fn(**norm_kwargs)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode=pad_mode,
            bias=bias,
        )
        self.activation_fn = activation_fn()
        if in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                padding=0,
                padding_mode=pad_mode,
                bias=bias,
            )
        self.residual = residual

    def forward(self, x):
        residual = x
        x = self.norm1(x)
        x = self.activation_fn(x)
        x = self.conv1(x)
        x = self.norm2(x)
        x = self.activation_fn(x)
        x = self.conv2(x)
        if self.use_conv_shortcut or residual.shape != x.shape:
            residual = self.shortcut(residual)
        if self.residual:
            return x + residual
        return x


def encoder(
    in_dim,
    hidden_dim,
    kernel_size=1,
    ks_res=1,
    num_layers=2,
    bias=True,
    num_groups=8,
    residual=False,
    final_channels=64,
):
    layers = [
        nn.Conv2d(
            in_dim,
            hidden_dim,
            kernel_size=kernel_size,
            padding=kernel_size // 2,
            padding_mode="reflect",
            bias=bias,
        ),
    ]

    current_channels = hidden_dim

    for down_idx in range(num_layers):
        layers.append(
            EncBlock(
                current_channels,
                current_channels,
                kernel_size=ks_res,
                pad_mode="reflect",
                norm_fn=nn.GroupNorm,
                norm_kwargs={
                    "num_groups": num_groups,
                    "num_channels": current_channels,
                },
                activation_fn=nn.SiLU,
                use_conv_shortcut=False,
                bias=bias,
                residual=residual,
            )
        )

        if down_idx == num_layers - 1:
            next_channels = final_channels
        else:
            next_channels = hidden_dim // (2 ** (down_idx + 1))

        # 2x spatial downsampling
        layers.append(
            nn.Conv2d(
                current_channels,
                next_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                padding_mode="reflect",
                bias=bias,
            )
        )
        current_channels = next_channels

    return nn.Sequential(*layers)


def DetailModule(in_chans, hidden_dim=128, out_dim=64, num_layers=2):
    """The Detail Module used in the paper: 4x downsampling, out_dim channels.

    in_chans is the number of input bands (3 for RGB, up to 13 for Sentinel-2).
    """
    return encoder(
        in_chans,
        hidden_dim,
        kernel_size=3,
        ks_res=3,
        num_layers=num_layers,
        final_channels=out_dim,
    )
