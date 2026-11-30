from __future__ import annotations

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models.optical_flow import (
    raft_small,
    Raft_Small_Weights,
)
from torchvision.models.optical_flow._utils import (
    make_coords_grid,
    upsample_flow,
)


class Model(nn.Module):
    def __init__(
        self,
        downsample_factor: Literal[2, 4, 8] = 4,
        pretrained: bool = True,
        progress: bool = True,
    ):
        super().__init__()

        if downsample_factor not in (2, 4, 8):
            raise ValueError(
                f"Invalid downsample factor: {downsample_factor}"
            )

        self.downsample_factor = downsample_factor

        weights = (
            Raft_Small_Weights.DEFAULT
            if pretrained
            else None
        )

        model = raft_small(
            weights=weights,
            progress=progress,
        )

        # Reuse original pretrained modules.
        self.feature_encoder = model.feature_encoder
        self.context_encoder = model.context_encoder
        self.corr_block = model.corr_block
        self.update_block = model.update_block

        self._adapt_encoder(self.feature_encoder)
        self._adapt_encoder(self.context_encoder)

    @staticmethod
    def _remove_downsampling(block: nn.Module) -> None:
        # Modify strides while preserving all parameters,
        # including the residual projection.
        for module in block.modules():
            if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
                module.stride = (1, 1)

    def _adapt_encoder(self, encoder: nn.Module) -> None:
        if self.downsample_factor <= 4:
            self._remove_downsampling(encoder.layer3[0])

        if self.downsample_factor <= 2:
            self._remove_downsampling(encoder.layer2[0])

        encoder.downsample_factor = self.downsample_factor

    def forward(
        self,
        image1: torch.Tensor,
        image2: torch.Tensor,
        num_flow_updates: int = 12,
    ) -> list[torch.Tensor]:

        if image1.shape != image2.shape:
            raise ValueError("Input shapes must match.")

        if num_flow_updates < 1:
            raise ValueError("At least one update is required.")

        b, _, h, w = image1.shape
        s = self.downsample_factor

        if h % s != 0 or w % s != 0:
            raise ValueError(
                f"Input dimensions must be divisible by {s}."
            )

        # Feature extraction.
        features = self.feature_encoder(
            torch.cat((image1, image2), dim=0)
        )
        fmap1, fmap2 = features.chunk(2, dim=0)

        hf, wf = fmap1.shape[-2:]

        if (hf, wf) != (h // s, w // s):
            raise RuntimeError("Unexpected feature resolution.")

        # All-pairs correlation pyramid.
        self.corr_block.build_pyramid(fmap1, fmap2)

        # Context extraction.
        context_out = self.context_encoder(image1)

        hidden_size = self.update_block.hidden_state_size

        hidden, context = torch.split(
            context_out,
            [hidden_size, context_out.shape[1] - hidden_size],
            dim=1,
        )

        hidden = torch.tanh(hidden)
        context = F.relu(context)

        # Coordinate grids at feature resolution.
        coords0 = make_coords_grid(b, hf, wf).to(image1.device)
        coords1 = coords0.clone()

        predictions = []

        for _ in range(num_flow_updates):
            coords1 = coords1.detach()

            corr = self.corr_block.index_pyramid(coords1)
            flow = coords1 - coords0

            hidden, delta_flow = self.update_block(
                hidden,
                context,
                corr,
                flow,
            )

            coords1 = coords1 + delta_flow

            # Upsample and convert flow to input pixel units.
            flow_up = upsample_flow(
                flow=coords1 - coords0,
                up_mask=None,
                factor=s,
            )

            predictions.append(flow_up)

        return predictions