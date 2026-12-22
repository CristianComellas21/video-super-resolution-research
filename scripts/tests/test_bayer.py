import torch

from utils.bayer import mosaic


def test_mosaic():
    rgb = torch.rand(15, 3, 128, 128)

    packed = mosaic(rgb)

    assert packed.shape == (15, 4, 64, 64)

    assert torch.equal(
        packed[:, 0],
        rgb[:, 0, 0::2, 0::2],
    )

    assert torch.equal(
        packed[:, 1],
        rgb[:, 1, 0::2, 1::2],
    )

    assert torch.equal(
        packed[:, 2],
        rgb[:, 1, 1::2, 0::2],
    )

    assert torch.equal(
        packed[:, 3],
        rgb[:, 2, 1::2, 1::2],
    )