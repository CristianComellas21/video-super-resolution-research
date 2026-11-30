import torch

from models.RAFT import Model

model = Model(
    size="small",
    downsample_factor=4,
    num_flow_updates=12,
).cuda().eval()

img1 = torch.rand(1, 3, 64, 64, device="cuda")
img2 = torch.rand_like(img1)

with torch.no_grad():
    flow = model(img1, img2)

print("Min height:", model.min_height)
print("Min width:", model.min_width)
print("Flow shape:", flow.shape)
print("Finite:", torch.isfinite(flow).all().item())
print("Parameters:", sum(p.numel() for p in model.parameters()))