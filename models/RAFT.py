from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.FlexibleRAFTSmall import Model as FlexibleRAFTSmall
from modules.blocks import OnDemandCorrBlock


class Model(nn.Module):
    def __init__(
        self,
        size: str = "large",
        custom_path: str | None = None,
        progress: bool = True,
        force_fp32: bool = True,
        min_height: int | None = None,
        min_width: int | None = None,
        downsample_factor: Literal[2, 4, 8] = 8,
        num_flow_updates: int = 12,
        corr_backend: Literal["all_pairs", "on_demand"] = "all_pairs",
        corr_chunk_size: int = 512,
    ):
        super().__init__()

        try:
            from torchvision.models.optical_flow import (
                Raft_Large_Weights,
                Raft_Small_Weights,
                raft_large,
                raft_small,
            )
        except Exception as exc:
            raise RuntimeError(
                "No pude importar RAFT desde torchvision. "
                "Necesitas torchvision>=0.14 con modelos optical_flow."
            ) from exc

        self.size = str(size).lower()

        if self.size not in {"large", "small"}:
            raise ValueError(f"Invalid RAFT size: {size}")

        if downsample_factor not in (2, 4, 8):
            raise ValueError(
                f"Invalid downsample_factor: {downsample_factor}"
            )

        if self.size == "large" and downsample_factor != 8:
            raise ValueError(
                "RAFT Large only supports downsample_factor=8."
            )

        if num_flow_updates < 1:
            raise ValueError("num_flow_updates must be >= 1.")

        self.downsample_factor = downsample_factor
        self.num_flow_updates = num_flow_updates
        self.force_fp32 = bool(force_fp32)
        
        if corr_backend not in ("all_pairs", "on_demand"):
            raise ValueError(f"Invalid corr_backend: {corr_backend}")

        if corr_chunk_size < 1:
            raise ValueError("corr_chunk_size must be >= 1.")


        # Select pretrained weights and architecture.
        if self.size == "small":
            default_weights = Raft_Small_Weights.DEFAULT

            if self.downsample_factor == 8:
                self.model = raft_small(
                    weights=default_weights if custom_path is None else None,
                    progress=progress,
                )
            else:
                self.model = FlexibleRAFTSmall(
                    downsample_factor=self.downsample_factor,
                    pretrained=custom_path is None,
                    progress=progress,
                )
        else:
            default_weights = Raft_Large_Weights.DEFAULT

            self.model = raft_large(
                weights=default_weights if custom_path is None else None,
                progress=progress,
            )

        # Load custom checkpoint if provided.
        if custom_path is not None:
            self._load_custom_checkpoint(Path(custom_path))
            
        # Optionally replace the original correlation backend.
        # Configure correlation backend.
        self.set_corr_backend(
            backend=corr_backend,
            chunk_size=corr_chunk_size,
        )

        # Official preprocessing.
        self.preprocess = default_weights.transforms()

        # Compute minimum supported resolution.
        num_levels = self.model.corr_block.num_levels
        min_feature_size = 2 ** num_levels
        min_input_size = self.downsample_factor * min_feature_size

        self.min_height = (
            min_input_size if min_height is None else int(min_height)
        )
        self.min_width = (
            min_input_size if min_width is None else int(min_width)
        )

        if self.min_height < min_input_size:
            raise ValueError(f"min_height must be >= {min_input_size}")

        if self.min_width < min_input_size:
            raise ValueError(f"min_width must be >= {min_input_size}")

    def _load_custom_checkpoint(self, ckpt_path: Path) -> None:
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No existe custom_path para RAFT: {ckpt_path}")

        checkpoint = torch.load(str(ckpt_path), map_location="cpu")
        if isinstance(checkpoint, dict):
            state_dict = checkpoint
            for key in ("state_dict", "model", "params"):
                if key in checkpoint and isinstance(checkpoint[key], dict):
                    state_dict = checkpoint[key]
                    break
        else:
            state_dict = checkpoint

        if isinstance(state_dict, dict):
            state_dict = {
                (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
                for k, v in state_dict.items()
            }

        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if len(missing) > 0 or len(unexpected) > 0:
            raise RuntimeError(
                "Error cargando custom_path en RAFT. "
                f"Missing keys: {missing[:10]} | Unexpected keys: {unexpected[:10]}"
            )


    def set_corr_backend(
        self,
        backend: Literal["all_pairs", "on_demand"],
        chunk_size: int | None = None,
    ) -> None:
        """Switch correlation backend without modifying learned weights."""

        from torchvision.models.optical_flow.raft import CorrBlock

        if backend not in ("all_pairs", "on_demand"):
            raise ValueError(f"Invalid corr_backend: {backend}")

        if chunk_size is None:
            chunk_size = getattr(self, "corr_chunk_size", 512)

        if chunk_size < 1:
            raise ValueError("corr_chunk_size must be >= 1.")

        current_corr = self.model.corr_block

        # Preserve correlation configuration.
        num_levels = current_corr.num_levels
        radius = current_corr.radius
        out_channels = current_corr.out_channels

        # Instantiate the requested correlation implementation.
        if backend == "all_pairs":
            new_corr = CorrBlock(
                num_levels=num_levels,
                radius=radius,
            )
        else:
            new_corr = OnDemandCorrBlock(
                num_levels=num_levels,
                radius=radius,
                chunk_size=chunk_size,
            )

        if new_corr.out_channels != out_channels:
            raise RuntimeError("Correlation channel count changed.")

        # Preserve device and training mode.
        device = next(self.model.parameters()).device
        new_corr = new_corr.to(device)
        new_corr.train(self.model.training)

        # Replace the correlation module.
        self.model.corr_block = new_corr

        # Update runtime configuration.
        self.corr_backend = backend
        self.corr_chunk_size = chunk_size

    def _pad_to_multiple(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, int, int]:

        h, w = a.shape[-2:]
        factor = self.downsample_factor

        pad_h = (-h) % factor
        pad_w = (-w) % factor

        if pad_h == 0 and pad_w == 0:
            return a, b, 0, 0

        padding = (0, pad_w, 0, pad_h)

        a_pad = F.pad(a, padding, mode="replicate")
        b_pad = F.pad(b, padding, mode="replicate")

        return a_pad, b_pad, pad_h, pad_w

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        return_all: bool = False,
    ) -> torch.Tensor | list[torch.Tensor]:

        if img1.shape != img2.shape:
            raise ValueError("Input shapes must match.")

        orig_h, orig_w = img1.shape[-2:]

        work_h = max(orig_h, self.min_height)
        work_w = max(orig_w, self.min_width)

        resized = (work_h, work_w) != (orig_h, orig_w)

        if resized:
            img1 = F.interpolate(
                img1, size=(work_h, work_w),
                mode="bilinear", align_corners=False,
            )

            img2 = F.interpolate(
                img2, size=(work_h, work_w),
                mode="bilinear", align_corners=False,
            )

        if self.force_fp32:
            with torch.autocast(
                device_type=img1.device.type,
                enabled=False,
            ):
                predictions = self._forward_impl(
                    img1.float(), img2.float()
                )
        else:
            predictions = self._forward_impl(img1, img2)

        if not return_all:
            predictions = predictions[-1:]

        if resized:
            scales = predictions[0].new_tensor([
                work_w / orig_w,
                work_h / orig_h,
            ]).view(1, 2, 1, 1)

            predictions = [
                F.interpolate(
                    flow,
                    size=(orig_h, orig_w),
                    mode="bilinear",
                    align_corners=False,
                ) / scales
                for flow in predictions
            ]

        if not all(torch.isfinite(p).all() for p in predictions):
            raise RuntimeError("RAFT produced NaN/Inf.")

        return predictions if return_all else predictions[-1]

    def _forward_impl(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
    ) -> list[torch.Tensor]:

        h, w = img1.shape[-2:]

        img1_pad, img2_pad, _, _ = self._pad_to_multiple(
            img1, img2
        )

        img1_pp, img2_pp = self.preprocess(
            img1_pad, img2_pad
        )

        try:
            flow_list = self.model(
                img1_pp,
                img2_pp,
                num_flow_updates=self.num_flow_updates,
            )

            return [flow[:, :, :h, :w] for flow in flow_list]

        finally:
            if isinstance(self.model.corr_block, OnDemandCorrBlock):
                self.model.corr_block.clear()