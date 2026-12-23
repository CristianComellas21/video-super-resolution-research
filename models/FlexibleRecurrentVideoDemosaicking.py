from typing import Optional, Sequence, Union

import torch
import torch.nn as nn
from basicsr.utils.registry import ARCH_REGISTRY

from models.FlexibleRecurrentVideoSR import (
    FillMode,
    HistoryFillMode,
    OutputMode,
)
from models.FlexibleRecurrentVideoSR import Model as BaseModel
from modules.upsampler_demosaicking import DemosaickingUpsampler as Upsampler
from utils.bayer import packed_bayer_to_pseudo_rgb


@ARCH_REGISTRY.register(suffix="demosaicking")
class Model(BaseModel):
    """Recurrent video demosaicking from packed RGGB inputs.

    Input:
        (N, T, 4, H, W)

    Output:
        (N, T_out, 3, 2H, 2W)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        feat_ch: int = 64,
        num_feat_blocks: int = 5,
        num_stages: int = 3,
        scale: int = 2,
        freeze_flownet: bool = True,
        flownet: nn.Module | None = None,
        output_mode: Union[OutputMode, str] = OutputMode.CENTER,
        fusions: Optional[Sequence[nn.Module]] = None,
        share_fusion: bool = True,
        fill_mode: Union[FillMode, str] = FillMode.HOLD_LAST,
        history_fill: Union[
            HistoryFillMode, str
        ] = HistoryFillMode.REPLICATE,
        reconstruction_fusion: nn.Module | None = None,
    ):
        if in_channels != 4:
            raise ValueError(
                "Packed Bayer input requires 4 channels"
            )

        if out_channels != 3:
            raise ValueError(
                "Demosaicking requires 3 output channels"
            )

        if scale != 2:
            raise ValueError(
                "Packed Bayer demosaicking requires scale=2"
            )

        super().__init__(
            in_channels=in_channels,
            feat_ch=feat_ch,
            num_feat_blocks=num_feat_blocks,
            num_stages=num_stages,
            scale=scale,
            freeze_flownet=freeze_flownet,
            flownet=flownet,
            output_mode=output_mode,
            fusions=fusions,
            share_fusion=share_fusion,
            fill_mode=fill_mode,
            history_fill=history_fill,
            reconstruction_fusion=reconstruction_fusion,
        )

        # Replace the original upsampler to output RGB.
        self.upsampler = Upsampler(
            feat_ch=feat_ch,
            scale=scale,
            out_ch=out_channels,
        )

    def compute_flows_adjacent(
        self,
        lqs: torch.Tensor,
    ):
        # SPyNet operates on a pseudo-RGB representation
        # at the packed Bayer resolution.
        rgb = packed_bayer_to_pseudo_rgb(lqs)

        return super().compute_flows_adjacent(rgb)

    def forward(
        self,
        lqs: torch.Tensor,
    ) -> torch.Tensor:

        N, T, C, H, W = lqs.shape

        assert T >= 1
        assert C == 4

        # Extract features from the original packed CFA.
        feats = self.feat_extractor(
            lqs.reshape(-1, C, H, W)
        ).reshape(N, T, -1, H, W)

        # Compute optical flows.
        if T == 1:
            flow_cur_to_prev = lqs.new_zeros(
                N, 1, 2, H, W
            )
            flow_cur_to_next = lqs.new_zeros(
                N, 1, 2, H, W
            )
        else:
            flow_fwd, flow_bwd = (
                self.compute_flows_adjacent(lqs)
            )

            flow_cur_to_prev = self._pad_flow_time_zeros(
                flow_bwd,
                left_zeros=1,
                right_zeros=0,
            )

            flow_cur_to_next = self._pad_flow_time_zeros(
                flow_fwd,
                left_zeros=0,
                right_zeros=1,
            )

        # Recurrent propagation.
        for s in range(self.num_stages):

            fusion_mod = (
                self.fusions[0]
                if len(self.fusions) == 1
                else self.fusions[s]
            )

            feats = self._run_stage(
                feats_in=feats,
                fusion_mod=fusion_mod,
                direction=self._stage_direction(s),
                flow_cur_to_prev=flow_cur_to_prev,
                flow_cur_to_next=flow_cur_to_next,
            )

        # Reconstruction.
        if self.output_mode == OutputMode.CENTER:
            t = T // 2

            reconstruction_feat = (
                self._get_reconstruction_feature(
                    feats=feats,
                    t=t,
                    flow_cur_to_prev=flow_cur_to_prev,
                    flow_cur_to_next=flow_cur_to_next,
                )
            )

            return self.upsampler(
                reconstruction_feat,
                lqs[:, t],
            ).unsqueeze(1)

        outs = []

        for t in range(T):

            reconstruction_feat = (
                self._get_reconstruction_feature(
                    feats=feats,
                    t=t,
                    flow_cur_to_prev=flow_cur_to_prev,
                    flow_cur_to_next=flow_cur_to_next,
                )
            )

            rgb_t = self.upsampler(
                reconstruction_feat,
                lqs[:, t],
            )

            outs.append(rgb_t)

        return torch.stack(outs, dim=1)