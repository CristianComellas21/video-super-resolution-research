import torch

from models.BasicVSROriginal import Model
from models.FlexibleRecurrentVideoSRDirectionalMem import OutputMode

model = Model(
    weights_root="checkpoints",
    output_mode=OutputMode.CENTER,
).cuda().eval()

x = torch.rand(1, 15, 3, 64, 64, device="cuda")

with torch.inference_mode():
    y = model(x)

print("Output:", y.shape)
print("Finite:", torch.isfinite(y).all().item())
print("Range:", y.min().item(), y.max().item())