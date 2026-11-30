
import torch

from models.EDVROriginal import Model
from models.FlexibleRecurrentVideoSRDirectionalMem import OutputMode


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Device: {device}")

    model = Model(
        weights_root="checkpoints",
        output_mode=OutputMode.CENTER,
    ).to(device).eval()

    # Simulate the input used by the framework
    x = torch.rand(
        1, 15, 3, 64, 64,
        device=device,
        dtype=torch.float32,
    )

    with torch.inference_mode():
        y = model(x)

    print("Input:", x.shape)
    print("Output:", y.shape)
    print("Finite:", torch.isfinite(y).all().item())
    print("Range:", y.min().item(), y.max().item())

    assert y.shape == (1, 1, 3, 256, 256)
    assert torch.isfinite(y).all(), "Non-finite values in output"

    print("EDVR-M CENTER: OK")

    # Test with the model's native temporal length
    x5 = x[:, 5:10]

    with torch.inference_mode():
        y5 = model(x5)

    assert y5.shape == (1, 1, 3, 256, 256)

    # Both inputs should select the same five center frames
    torch.testing.assert_close(y, y5)

    print("EDVR-M temporal window: OK")

    # Test ALL mode with a five-frame sequence
    model.output_mode = type(model.output_mode)(OutputMode.ALL)

    with torch.inference_mode():
        y_all = model(x5)

    assert y_all.shape == (1, 5, 3, 256, 256)
    assert torch.isfinite(y_all).all()

    print("EDVR-M ALL: OK")
    print("All tests passed!")


if __name__ == "__main__":
    main()
