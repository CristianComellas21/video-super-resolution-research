from __future__ import annotations

import torch
from basicsr.archs.spynet_arch import SpyNet
from torch import nn


class Model(nn.Module):
    def __init__(
        self,
        custom_path: str | None = None,
        force_fp32: bool = True,
    ):
        super().__init__()

        self.model = SpyNet(load_path=custom_path)
        self.force_fp32 = force_fp32

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        return_all: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:

        if self.force_fp32:
            with torch.autocast(
                device_type=img1.device.type,
                enabled=False,
            ):
                flow = self.model(img1.float(), img2.float())
        else:
            flow = self.model(img1, img2)

        return [flow] if return_all else flow