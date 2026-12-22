import logging

import torch

from datasets.DatasetVideoRecurrent import (
    Dataset as BaseDataset,
    _read_img_seq,
)

from utils.bayer import mosaic


logger = logging.getLogger(__name__)


class Dataset(BaseDataset):
    """Video demosaicking dataset with synthetic RGGB observations.

    Input:
        (T, 4, H // 2, W // 2)

    Ground truth:
        (T, 3, H, W)
    """

    def __init__(
        self,
        dataroot_gt,
        seq_len,
        dataname=None,
        scale=2,
        *args,
        **kwargs,
    ):
        if scale != 2:
            raise ValueError(
                "Packed Bayer demosaicking requires scale=2"
            )

        super().__init__(
            dataroot_gt=dataroot_gt,
            dataroot_lq=dataroot_gt,
            seq_len=seq_len,
            dataname=dataname,
            scale=scale,
            *args,
            **kwargs,
        )

    def __getitem__(self, index):
        folder, start = self.samples[index]
        end = start + self.seq_len

        gt_paths = self._gt_paths[folder][start:end]

        # Load the original RGB sequence.
        imgs_gt = _read_img_seq(gt_paths)

        # Crop RGB before generating the CFA.
        imgs_gt = self._crop_rgb(imgs_gt)

        # Apply consistent spatial and temporal augmentations.
        _, imgs_gt = self._apply_augmentations(
            imgs_gt,
            imgs_gt,
        )

        # Generate packed RGGB observations.
        imgs_lq = mosaic(imgs_gt)

        logger.debug(
            f"Sample {index}: folder={folder}, "
            f"start={start}, end={end}, "
            f"LQ={imgs_lq.shape}, GT={imgs_gt.shape}"
        )

        return {
            "L": imgs_lq,
            "H": imgs_gt,
            "folder": str(folder),
            "lq_path": gt_paths,
            "gt_path": gt_paths,
            "start": start,
            "idx": f"{start}/{len(self._gt_paths[folder])}",
        }

    def _crop_rgb(self, imgs):
        """Crop RGB sequences before Bayer subsampling.

        spatial_crop_size refers to the packed input resolution.
        """
        _, _, h, w = imgs.shape

        # Ensure even dimensions for Bayer subsampling.
        h = h - h % 2
        w = w - w % 2

        imgs = imgs[..., :h, :w]

        if self.spatial_crop_size is None:
            return imgs.contiguous()

        if isinstance(self.spatial_crop_size, int):
            crop_h = crop_w = self.spatial_crop_size
        else:
            crop_h, crop_w = self.spatial_crop_size

        # Convert packed crop size to RGB resolution.
        crop_h *= self.scale
        crop_w *= self.scale

        if crop_h <= 0 or crop_w <= 0:
            raise ValueError(
                f"Invalid crop size: ({crop_h}, {crop_w})"
            )

        if crop_h > h or crop_w > w:
            raise ValueError(
                f"Crop ({crop_h}, {crop_w}) exceeds "
                f"image dimensions ({h}, {w})"
            )

        h_max = (h - crop_h) // 2
        w_max = (w - crop_w) // 2

        if self.spatial_crop_mode == "center":
            top = 2 * (h_max // 2)
            left = 2 * (w_max // 2)
        else:
            top = 2 * torch.randint(
                0, h_max + 1, (1,)
            ).item()

            left = 2 * torch.randint(
                0, w_max + 1, (1,)
            ).item()

        return imgs[
            ...,
            top:top + crop_h,
            left:left + crop_w,
        ].contiguous()

    @property
    def name(self):
        return (
            f"DatasetVideoRecurrentDemosaicking_"
            f"{self.dataname}_"
            f"seq{self.seq_len}_"
            f"stride{self.stride}"
        )