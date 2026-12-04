from pathlib import Path

import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset as TorchDataset


def read_flo(path):
    with open(path, "rb") as f:
        magic = np.fromfile(f, dtype="<f4", count=1).item()

        if magic != 202021.25:
            raise ValueError(f"Invalid .flo file: {path}")

        w, h = np.fromfile(f, dtype="<i4", count=2)

        flow = np.fromfile(f, dtype="<f4")

    return flow.reshape(h, w, 2)


def read_image(path):
    with Image.open(path) as img:
        return np.asarray(
            img.convert("RGB"), dtype=np.float32
        ) / 255.0


def read_mask(path):
    with Image.open(path) as img:
        return np.asarray(img.convert("L")) > 0


class Dataset(TorchDataset):

    def __init__(
        self,
        dataroot,
        split="train",
        dataname="Sintel",
        rendering_passes=("clean", "final"),
        spatial_crop_size=64,
        spatial_crop_mode="random",
        use_hflip=False,
        use_vflip=False,
        use_rot=False,
        max_samples=None,
        num_val_sequences=5,
        split_seed=42,
        **kwargs,
    ):
        super().__init__()

        self.root = Path(dataroot)
        self.dataname = dataname
        self.split = split

        self.crop_size = spatial_crop_size
        self.crop_mode = spatial_crop_mode

        self.use_hflip = use_hflip
        self.use_vflip = use_vflip
        self.use_rot = use_rot

        if split not in ("train", "val", "test"):
            raise ValueError(f"Invalid split: {split}")

        if spatial_crop_mode not in ("random", "center"):
            raise ValueError("Invalid spatial_crop_mode")

        sequences = sorted(
            p.name
            for p in (self.root / "flow").iterdir()
            if p.is_dir()
        )

        rng = np.random.default_rng(split_seed)

        val_sequences = set(
            rng.choice(
                sequences,
                size=num_val_sequences,
                replace=False,
            ).tolist()
        )

        if split == "train":
            selected = [
                s for s in sequences if s not in val_sequences
            ]
        else:
            selected = sorted(val_sequences)

        self.samples = []

        for rendering in rendering_passes:
            for seq in selected:

                flow_dir = self.root / "flow" / seq
                image_dir = self.root / rendering / seq

                for flow_path in sorted(flow_dir.glob("*.flo")):

                    stem = flow_path.stem
                    frame_idx = int(stem.split("_")[-1])

                    img1_path = image_dir / f"{stem}.png"

                    img2_path = image_dir / (
                        f"frame_{frame_idx + 1:04d}.png"
                    )

                    invalid_path = (
                        self.root / "invalid" / seq / f"{stem}.png"
                    )

                    occ_path = (
                        self.root / "occlusions" / seq / f"{stem}.png"
                    )

                    paths = (
                        img1_path,
                        img2_path,
                        flow_path,
                        invalid_path,
                        occ_path,
                    )

                    for path in paths:
                        if not path.is_file():
                            raise FileNotFoundError(path)

                    self.samples.append(
                        (*paths, rendering, seq)
                    )

        if max_samples is not None:
            self.samples = self.samples[:int(max_samples)]

        if not self.samples:
            raise RuntimeError("No Sintel samples found.")

        print(
            f"Sintel {split}: "
            f"{len(self.samples)} samples, "
            f"{len(selected)} sequences"
        )

        print(f"Sequences: {selected}")

    def __len__(self):
        return len(self.samples)

    def name(self):
        return self.dataname

    def __getitem__(self, index):

        (
            p1, p2, pf, pi, po, rendering, seq
        ) = self.samples[index]

        img1 = read_image(p1)
        img2 = read_image(p2)

        flow = read_flo(pf)

        invalid = read_mask(pi)
        occluded = read_mask(po)

        valid = (
            ~invalid
            & np.isfinite(flow).all(axis=-1)
            & (np.abs(flow) < 1e8).all(axis=-1)
        )

        flow = np.where(valid[..., None], flow, 0.0)

        h, w = flow.shape[:2]

        if not (
            img1.shape[:2] == img2.shape[:2]
            == valid.shape == occluded.shape == (h, w)
        ):
            raise ValueError(f"Shape mismatch: {pf}")

        if self.crop_size is not None:
            c = int(self.crop_size)

            if h < c or w < c:
                raise ValueError(f"Crop larger than image: {pf}")

            if self.crop_mode == "random":
                y = np.random.randint(0, h - c + 1)
                x = np.random.randint(0, w - c + 1)
            else:
                y = (h - c) // 2
                x = (w - c) // 2

            img1 = img1[y:y+c, x:x+c]
            img2 = img2[y:y+c, x:x+c]

            flow = flow[y:y+c, x:x+c]
            valid = valid[y:y+c, x:x+c]
            occluded = occluded[y:y+c, x:x+c]

        img1 = torch.from_numpy(
            np.ascontiguousarray(img1)
        ).permute(2, 0, 1)

        img2 = torch.from_numpy(
            np.ascontiguousarray(img2)
        ).permute(2, 0, 1)

        flow = torch.from_numpy(
            np.ascontiguousarray(flow)
        ).permute(2, 0, 1).float()

        valid = torch.from_numpy(
            np.ascontiguousarray(valid)
        ).bool()

        occluded = torch.from_numpy(
            np.ascontiguousarray(occluded)
        ).bool()

        # Horizontal flip.
        if self.use_hflip and np.random.rand() < 0.5:
            img1 = img1.flip(-1)
            img2 = img2.flip(-1)

            flow = flow.flip(-1)
            flow[0] *= -1

            valid = valid.flip(-1)
            occluded = occluded.flip(-1)

        # Vertical flip.
        if self.use_vflip and np.random.rand() < 0.5:
            img1 = img1.flip(-2)
            img2 = img2.flip(-2)

            flow = flow.flip(-2)
            flow[1] *= -1

            valid = valid.flip(-2)
            occluded = occluded.flip(-2)

        # Transpose.
        if self.use_rot and np.random.rand() < 0.5:
            img1 = img1.transpose(-2, -1)
            img2 = img2.transpose(-2, -1)

            flow = flow.transpose(-2, -1)[[1, 0]]

            valid = valid.transpose(-2, -1)
            occluded = occluded.transpose(-2, -1)

        return {
            "img1": img1.contiguous(),
            "img2": img2.contiguous(),
            "flow": flow.contiguous(),
            "valid": valid.contiguous(),
            "occluded": occluded.contiguous(),
            "rendering": rendering,
            "folder": seq,
            "idx": pf.stem,
        }