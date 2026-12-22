import torch

from modules.upsampler import UpsamplerBest
from utils.bayer import demosaic_bilinear


class DemosaickingUpsampler(UpsamplerBest):
    """Residual reconstruction from packed Bayer features."""

    def __init__(
        self,
        feat_ch: int = 64,
        scale: int = 2,
        out_ch: int = 3,
        num_hr_blocks: int = 4,
    ):
        if scale != 2:
            raise ValueError("Demosaicking requires scale=2")

        if out_ch != 3:
            raise ValueError("Demosaicking requires RGB output")

        super().__init__(
            feat_ch=feat_ch,
            scale=scale,
            out_ch=out_ch,
            num_hr_blocks=num_hr_blocks,
        )

    def forward(
        self,
        feat: torch.Tensor,
        lq: torch.Tensor,
    ) -> torch.Tensor:

        # LR refinement
        x = self.act(self.conv_before(feat))

        # Upsampling
        for stage in self.up_stages:
            x = stage(x)

        # HR refinement
        x = self.hr_body(x)

        # Output projection
        x = self.conv_out(x)

        # Bilinear demosaicking residual base
        base = demosaic_bilinear(lq)

        return x + base