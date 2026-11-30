import torch
from torchvision.models.optical_flow._utils import make_coords_grid
from torchvision.models.optical_flow.raft import CorrBlock

from modules.blocks import OnDemandCorrBlock

torch.manual_seed(42)
torch.set_float32_matmul_precision("highest")
torch.backends.cuda.matmul.allow_tf32 = False

original = CorrBlock(num_levels=4, radius=3)

adapted = OnDemandCorrBlock(
    num_levels=4,
    radius=3,
    chunk_size=512,
)

with torch.inference_mode():
    fmap1 = torch.randn(1, 128, 32, 32, device="cuda")
    fmap2 = torch.randn_like(fmap1)

    coords = make_coords_grid(1, 32, 32).cuda()
    coords = coords + torch.randn_like(coords) * 2

    original.build_pyramid(fmap1, fmap2)
    adapted.build_pyramid(fmap1, fmap2)

    a = original.index_pyramid(coords)
    b = adapted.index_pyramid(coords)

    print("Original:", a.shape)
    print("Adapted:", b.shape)
    print("Max error:", (a - b).abs().max().item())
    print("Mean error:", (a - b).abs().mean().item())

    torch.testing.assert_close(
        a, b,
        atol=3e-5,
        rtol=3e-5,
    )