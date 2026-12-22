import torch
import torch.nn.functional as F


def mosaic(image: torch.Tensor) -> torch.Tensor:
    """Extract packed RGGB Bayer planes from RGB images.

    Input:
        (..., 3, H, W)

    Output:
        (..., 4, H // 2, W // 2)

    Channel order:
        R, G1, G2, B
    """
    if image.ndim < 3 or image.shape[-3] != 3:
        raise ValueError(
            f"Expected (..., 3, H, W), got {image.shape}"
        )

    h, w = image.shape[-2:]

    if h % 2 != 0 or w % 2 != 0:
        raise ValueError(
            f"Bayer mosaic requires even spatial dimensions, "
            f"got ({h}, {w})"
        )

    red = image[..., 0, 0::2, 0::2]
    green_red = image[..., 1, 0::2, 1::2]
    green_blue = image[..., 1, 1::2, 0::2]
    blue = image[..., 2, 1::2, 1::2]

    return torch.stack(
        (red, green_red, green_blue, blue),
        dim=-3,
    )
    
    
def packed_bayer_to_pseudo_rgb(
    image: torch.Tensor,
) -> torch.Tensor:
    """Generate a low-resolution RGB approximation.

    Input:
        (..., 4, H, W)

    Output:
        (..., 3, H, W)
    """
    if image.shape[-3] != 4:
        raise ValueError(
            f"Expected 4 channels, got {image.shape[-3]}"
        )

    red, green_red, green_blue, blue = image.unbind(
        dim=-3
    )

    green = (green_red + green_blue) * 0.5

    return torch.stack(
        (red, green, blue),
        dim=-3,
    )
    



def demosaic_bilinear(packed: torch.Tensor) -> torch.Tensor:
    """Bilinear demosaicking of packed RGGB observations.

    Input:
        (..., 4, H, W)

    Output:
        (..., 3, 2H, 2W)

    Channel order:
        R, G1, G2, B

    Observed CFA samples are preserved.
    """
    if packed.ndim < 3 or packed.shape[-3] != 4:
        raise ValueError(
            f"Expected (..., 4, H, W), got {packed.shape}"
        )

    leading_shape = packed.shape[:-3]
    h, w = packed.shape[-2:]

    packed = packed.reshape(-1, 4, h, w)
    n = packed.shape[0]

    # Sparse RGB image.
    rgb = packed.new_zeros(n, 3, 2 * h, 2 * w)

    rgb[:, 0, 0::2, 0::2] = packed[:, 0]
    rgb[:, 1, 0::2, 1::2] = packed[:, 1]
    rgb[:, 1, 1::2, 0::2] = packed[:, 2]
    rgb[:, 2, 1::2, 1::2] = packed[:, 3]

    # CFA sampling masks (shared across the batch).
    mask = packed.new_zeros(1, 3, 2 * h, 2 * w)

    mask[:, 0, 0::2, 0::2] = 1
    mask[:, 1, 0::2, 1::2] = 1
    mask[:, 1, 1::2, 0::2] = 1
    mask[:, 2, 1::2, 1::2] = 1

    # Bilinear interpolation kernel.
    kernel = packed.new_tensor([
        [1., 2., 1.],
        [2., 4., 2.],
        [1., 2., 1.],
    ])

    kernel = kernel.reshape(1, 1, 3, 3)
    kernel = kernel.repeat(3, 1, 1, 1)

    numerator = F.conv2d(
        rgb,
        kernel,
        padding=1,
        groups=3,
    )

    denominator = F.conv2d(
        mask,
        kernel,
        padding=1,
        groups=3,
    )

    interpolated = numerator / denominator.clamp_min(1e-6)

    # Explicitly preserve observed CFA samples.
    rgb = torch.where(
        mask.bool(),
        rgb,
        interpolated,
    )

    return rgb.reshape(
        *leading_shape,
        3,
        2 * h,
        2 * w,
    )