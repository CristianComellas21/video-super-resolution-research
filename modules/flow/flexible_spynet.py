import math
from pathlib import Path
from typing import Optional, Sequence, Union

import torch
from torch import nn
from torch.nn import functional as F

from basicsr.archs.spynet_arch import BasicModule
from basicsr.archs.arch_util import flow_warp


class FlexibleSpyNet(nn.Module):
    """
    Configurable variant of BasicSR SpyNet.

    Pyramid levels follow the original SpyNet convention:

        Level 0: 1/32
        Level 1: 1/16
        Level 2: 1/8
        Level 3: 1/4
        Level 4: 1/2
        Level 5: 1

    The model supports:
        - Truncating coarse and fine pyramid levels.
        - External input downsampling.
        - Configurable image downsampling.
        - Configurable final flow upsampling.
        - Loading weights from the original SpyNet.

    Regardless of the internal estimation resolution, the returned
    flow is expressed in pixels of the original input resolution.

    Flow convention:
        channel 0: dx
        channel 1: dy
    """

    NUM_LEVELS = 6
    MAX_LEVEL = NUM_LEVELS - 1
    PYRAMID_FACTOR = 2 ** MAX_LEVEL

    def __init__(
        self,
        start_level: int = 0,
        end_level: int = 5,
        input_downsample: int = 1,
        downsample_mode: str = "avg_pool",
        input_downsample_mode: str = "area",
        upsample_mode: str = "bilinear",
        load_path: str | Path | None = None,
        alignment_mode: str = "original",
        active_levels: Sequence[int] | None = None,
        pyramid_mode: str = "original",
    ):
        super().__init__()

        # -------------------------
        # Module selection
        # -------------------------

        if active_levels is None:

            start_level = int(start_level)
            end_level = int(end_level)

            if not (
                0 <= start_level
                <= end_level
                <= self.MAX_LEVEL
            ):
                raise ValueError(
                    "Expected "
                    "0 <= start_level <= end_level <= 5, "
                    f"got {start_level}, {end_level}."
                )

            levels = tuple(
                range(start_level, end_level + 1)
            )

        else:

            levels = tuple(
                int(level) for level in active_levels
            )

            if not levels:
                raise ValueError(
                    "active_levels cannot be empty."
                )

            if any(
                level < 0 or level > self.MAX_LEVEL
                for level in levels
            ):
                raise ValueError(
                    f"Invalid active_levels: {levels}"
                )

            if any(
                a >= b
                for a, b in zip(levels, levels[1:])
            ):
                raise ValueError(
                    "active_levels must be strictly increasing "
                    "and contain no duplicates."
                )

        self._active_levels = levels

        self.start_level = levels[0]
        self.end_level = levels[-1]

        # -------------------------
        # Spatial configuration
        # -------------------------

        self.input_downsample = int(input_downsample)

        self.pyramid_mode = pyramid_mode
        self.alignment_mode = alignment_mode

        self.downsample_mode = downsample_mode
        self.input_downsample_mode = input_downsample_mode
        self.upsample_mode = upsample_mode

        if self.input_downsample < 1:
            raise ValueError(
                "input_downsample must be >= 1."
            )

        if self.pyramid_mode not in {
            "original",
            "compact",
        }:
            raise ValueError(
                f"Invalid pyramid_mode: {self.pyramid_mode}"
            )

        if self.alignment_mode not in {
            "original",
            "adaptive",
        }:
            raise ValueError(
                f"Invalid alignment_mode: {self.alignment_mode}"
            )

        valid_downsample_modes = {
            "avg_pool",
            "area",
            "bilinear",
            "bicubic",
        }

        valid_upsample_modes = {
            "nearest",
            "nearest-exact",
            "bilinear",
            "bicubic",
        }

        if self.downsample_mode not in valid_downsample_modes:
            raise ValueError(
                f"Invalid downsample_mode: {self.downsample_mode}"
            )

        if (
            self.input_downsample_mode
            not in valid_downsample_modes
        ):
            raise ValueError(
                "Invalid input_downsample_mode: "
                f"{self.input_downsample_mode}"
            )

        if self.upsample_mode not in valid_upsample_modes:
            raise ValueError(
                f"Invalid upsample_mode: {self.upsample_mode}"
            )

        # -------------------------
        # Selected SpyNet modules
        # -------------------------

        self.basic_module = nn.ModuleDict({
            str(level): BasicModule()
            for level in self.active_levels
        })

        # -------------------------
        # RGB normalization
        # -------------------------

        self.register_buffer(
            "mean",
            torch.tensor(
                [0.485, 0.456, 0.406]
            ).view(1, 3, 1, 1),
        )

        self.register_buffer(
            "std",
            torch.tensor(
                [0.229, 0.224, 0.225]
            ).view(1, 3, 1, 1),
        )

        # -------------------------
        # Pretrained weights
        # -------------------------

        if load_path is not None:
            self.load_pretrained(load_path)

    # =========================================================
    # Properties
    # =========================================================

    @property
    def active_levels(self) -> tuple[int, ...]:
        return self._active_levels


    @property
    def num_levels(self) -> int:
        return len(self.active_levels)


    @property
    def level_scales(self) -> dict[int, int]:
        """
        Mapping from pretrained module indices to spatial
        downsampling factors relative to the aligned input.

        Original:
            G_l -> 2 ** (5 - l)

        Compact:
            G_l -> 2 ** (N - 1 - position)
        """

        if self.pyramid_mode == "original":

            return {
                level: 2 ** (self.MAX_LEVEL - level)
                for level in self.active_levels
            }

        return {
            level: 2 ** (self.num_levels - 1 - index)
            for index, level in enumerate(
                self.active_levels
            )
        }


    @property
    def pyramid_depth(self) -> int:
        """
        Number of factor-2 reductions needed to construct
        the coarsest spatial resolution.
        """

        return max(
            self.level_scales.values()
        ).bit_length() - 1


    @property
    def alignment_factor(self) -> int:

        if self.alignment_mode == "original":
            return self.PYRAMID_FACTOR

        return max(
            self.level_scales.values()
        )


    @property
    def nominal_coarse_downsample(self) -> int:
        """
        Nominal downsampling of the coarsest active level
        relative to the original input resolution.
        """

        return (
            self.input_downsample
            * self.level_scales[self.start_level]
        )


    @property
    def nominal_flow_downsample(self) -> int:
        """
        Nominal downsampling of the final estimated flow
        relative to the original input resolution.
        """

        return (
            self.input_downsample
            * self.level_scales[self.end_level]
        )

    # =========================================================
    # Weight loading
    # =========================================================

    def load_original_state_dict(self, state_dict):
        """
        Load selected levels from an original BasicSR SpyNet
        state dict.

        Original module indices are preserved.

        Normalization buffers are optional because some
        pretrained SpyNet checkpoints do not include them.
        """

        expected = self.state_dict()
        selected = {}

        for key in expected:

            if key in state_dict:
                selected[key] = state_dict[key]

            elif key in {"mean", "std"}:
                selected[key] = expected[key]

            else:
                raise KeyError(
                    "Missing required SpyNet parameter: "
                    f"{key}"
                )

        self.load_state_dict(
            selected,
            strict=True,
        )

    def load_pretrained(
        self,
        path: Union[str, Path],
    ):
        """
        Load a standalone SpyNet checkpoint.

        Supported formats:
            {"params": state_dict}
            {"state_dict": state_dict}
            raw state_dict
        """

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True,
        )

        if "params" in checkpoint:
            state_dict = checkpoint["params"]

        elif "state_dict" in checkpoint:
            state_dict = checkpoint["state_dict"]

        else:
            state_dict = checkpoint

        self.load_original_state_dict(state_dict)

    @classmethod
    def from_spynet(
        cls,
        spynet: nn.Module,
        **kwargs,
    ):
        """
        Construct FlexibleSpyNet from an existing SpyNet instance.

        This preserves its actual current weights, including
        weights fine-tuned as part of a VSR checkpoint.
        """

        model = cls(**kwargs)

        model.load_original_state_dict(
            spynet.state_dict()
        )

        parameter = next(
            spynet.parameters(),
            None,
        )

        if parameter is not None:
            model.to(
                device=parameter.device,
                dtype=parameter.dtype,
            )

        model.train(spynet.training)

        return model

    # =========================================================
    # Image preprocessing
    # =========================================================

    def preprocess(
        self,
        tensor_input: torch.Tensor,
    ) -> torch.Tensor:

        return (
            tensor_input - self.mean
        ) / self.std

    @staticmethod
    def _downsample_image(
        image: torch.Tensor,
        factor: int,
        mode: str,
    ) -> torch.Tensor:

        if factor == 1:
            return image

        h, w = image.shape[-2:]

        target_h = max(1, h // factor)
        target_w = max(1, w // factor)

        if mode == "avg_pool":

            if h >= factor and w >= factor:
                return F.avg_pool2d(
                    image,
                    kernel_size=factor,
                    stride=factor,
                    count_include_pad=False,
                )

            return F.adaptive_avg_pool2d(
                image,
                output_size=(target_h, target_w),
            )

        if mode == "area":
            return F.interpolate(
                image,
                size=(target_h, target_w),
                mode="area",
            )

        if mode in {"bilinear", "bicubic"}:
            return F.interpolate(
                image,
                size=(target_h, target_w),
                mode=mode,
                align_corners=False,
                antialias=True,
            )

        raise ValueError(
            f"Unsupported downsampling mode: {mode}"
        )

    # =========================================================
    # Flow resizing
    # =========================================================

    @staticmethod
    def resize_flow(
        flow: torch.Tensor,
        size: tuple[int, int],
        mode: str = "bilinear",
        align_corners: bool = False,
    ) -> torch.Tensor:
        """
        Resize a dense optical flow field and convert its
        displacement magnitudes to the target pixel units.
        """

        h, w = flow.shape[-2:]
        target_h, target_w = size

        if (h, w) == (target_h, target_w):
            return flow

        if mode in {"bilinear", "bicubic"}:

            resized = F.interpolate(
                flow,
                size=size,
                mode=mode,
                align_corners=align_corners,
            )

        else:

            resized = F.interpolate(
                flow,
                size=size,
                mode=mode,
            )

        scale = flow.new_tensor([
            target_w / w,
            target_h / h,
        ]).view(1, 2, 1, 1)

        return resized * scale

    # =========================================================
    # Pyramid construction
    # =========================================================

    def _build_pyramid(
        self,
        image: torch.Tensor,
    ) -> dict[int, torch.Tensor]:
        """
        Build spatial pyramid independently of pretrained
        SpyNet module indices.

        Returns:
            Dictionary mapping active module indices to
            their corresponding image representations.
        """

        level_scales = self.level_scales

        scale_to_level = {
            scale: level
            for level, scale in level_scales.items()
        }

        max_scale = max(level_scales.values())

        pyramid = {}

        current = self.preprocess(image)
        current_scale = 1

        while True:

            if current_scale in scale_to_level:

                level = scale_to_level[current_scale]

                pyramid[level] = current

            if current_scale == max_scale:
                break

            current = self._downsample_image(
                current,
                factor=2,
                mode=self.downsample_mode,
            )

            current_scale *= 2

        return pyramid

    # =========================================================
    # Coarse-to-fine flow estimation
    # =========================================================

    def process(
        self,
        ref: torch.Tensor,
        supp: torch.Tensor,
    ) -> torch.Tensor:

        ref_pyramid = self._build_pyramid(ref)
        supp_pyramid = self._build_pyramid(supp)

        flow = None

        for level in self.active_levels:

            ref_level = ref_pyramid[level]
            supp_level = supp_pyramid[level]

            b, _, h, w = ref_level.shape

            # -------------------------
            # Initial flow
            # -------------------------

            if flow is None:

                upsampled_flow = ref_level.new_zeros(
                    b,
                    2,
                    h,
                    w,
                )

            else:

                # Resize according to the actual spatial
                # resolution of the next pyramid level.

                upsampled_flow = self.resize_flow(
                    flow,
                    size=(h, w),
                    mode="bilinear",
                    align_corners=True,
                )

            # -------------------------
            # Warp supporting image
            # -------------------------

            supp_warped = flow_warp(
                supp_level,
                upsampled_flow.permute(
                    0, 2, 3, 1
                ),
                interp_mode="bilinear",
                padding_mode="border",
            )

            # -------------------------
            # Residual flow refinement
            # -------------------------

            module_input = torch.cat([
                ref_level,
                supp_warped,
                upsampled_flow,
            ], dim=1)

            residual_flow = self.basic_module[
                str(level)
            ](module_input)

            flow = (
                upsampled_flow
                + residual_flow
            )

        return flow

    # =========================================================
    # Forward
    # =========================================================

    def forward(
        self,
        ref: torch.Tensor,
        supp: torch.Tensor,
    ) -> torch.Tensor:

        if ref.shape != supp.shape:
            raise ValueError(
                "Reference and supporting images "
                "must have identical shapes."
            )

        if ref.ndim != 4 or ref.shape[1] != 3:
            raise ValueError(
                "Expected RGB inputs with shape "
                "(B, 3, H, W)."
            )

        original_h, original_w = ref.shape[-2:]

        # -------------------------
        # Optional external reduction
        # -------------------------

        if self.input_downsample > 1:

            ref = self._downsample_image(
                ref,
                factor=self.input_downsample,
                mode=self.input_downsample_mode,
            )

            supp = self._downsample_image(
                supp,
                factor=self.input_downsample,
                mode=self.input_downsample_mode,
            )

        # -------------------------
        # Original SpyNet resizing
        # -------------------------

        h, w = ref.shape[-2:]

        factor = self.alignment_factor

        h_aligned = math.ceil(h / factor) * factor

        w_aligned = math.ceil(w / factor) * factor

        ref = F.interpolate(
            ref,
            size=(h_aligned, w_aligned),
            mode="bilinear",
            align_corners=False,
        )

        supp = F.interpolate(
            supp,
            size=(h_aligned, w_aligned),
            mode="bilinear",
            align_corners=False,
        )

        # -------------------------
        # Coarse-to-fine estimation
        # -------------------------

        flow = self.process(
            ref,
            supp,
        )

        # -------------------------
        # Restore original coordinates
        # -------------------------

        flow = self.resize_flow(
            flow,
            size=(original_h, original_w),
            mode=self.upsample_mode,
            align_corners=False,
        )

        return flow

    # =========================================================
    # Representation
    # =========================================================

    def extra_repr(self) -> str:

        return (
            f"levels={self.active_levels}, "
            f"pyramid_mode={self.pyramid_mode}, "
            f"level_scales={self.level_scales}, "
            f"pyramid_depth={self.pyramid_depth}, "
            f"input_downsample={self.input_downsample}, "
            f"nominal_coarse_downsample="
            f"{self.nominal_coarse_downsample}, "
            f"nominal_flow_downsample="
            f"{self.nominal_flow_downsample}, "
            f"alignment_mode={self.alignment_mode}, "
            f"alignment_factor={self.alignment_factor}, "
            f"downsample_mode={self.downsample_mode}, "
            f"input_downsample_mode="
            f"{self.input_downsample_mode}, "
            f"upsample_mode={self.upsample_mode}"
        )