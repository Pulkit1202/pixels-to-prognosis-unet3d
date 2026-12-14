"""3D Residual U-Net architecture for multi-modal brain tumor MRI segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn


def _resolve_group_count(num_channels: int, max_groups: int) -> int:
    """Return the largest divisor of `num_channels` that is <= `max_groups`."""
    groups = min(max_groups, num_channels)
    while num_channels % groups != 0 and groups > 1:
        groups -= 1
    return groups


class ResBlock3D(nn.Module):
    """3D residual convolutional block with GroupNorm and SiLU activations."""

    def __init__(self, in_ch: int, out_ch: int, num_groups: int = 8) -> None:
        super().__init__()
        g1 = _resolve_group_count(in_ch, num_groups)
        g2 = _resolve_group_count(out_ch, num_groups)

        self.conv1 = nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(g1, out_ch)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv3d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(g2, out_ch)
        self.skip: nn.Module = (
            nn.Sequential(
                nn.Conv3d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.GroupNorm(g2, out_ch),
            )
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.act(self.norm1(self.conv1(x)))
        h = self.norm2(self.conv2(h))
        return self.act(h + self.skip(x))


class UNet3D(nn.Module):
    """3D encoder-decoder U-Net predicting [WT, TC, ET] probability logits."""

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_ch: int = 24,
    ) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_ch, base_ch * 2, base_ch * 4, base_ch * 8

        self.enc1 = ResBlock3D(in_channels, c1)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = ResBlock3D(c1, c2)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = ResBlock3D(c2, c3)
        self.pool3 = nn.MaxPool3d(2)

        self.bottleneck = ResBlock3D(c3, c4)

        self.up3 = nn.ConvTranspose3d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = ResBlock3D(c3 * 2, c3)
        self.up2 = nn.ConvTranspose3d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = ResBlock3D(c2 * 2, c2)
        self.up1 = nn.ConvTranspose3d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = ResBlock3D(c1 * 2, c1)

        self.head = nn.Conv3d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)
