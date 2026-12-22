import argparse

import torch

from basicsr.archs.spynet_arch import SpyNet

from modules.flow.flexible_spynet import FlexibleSpyNet


def count_parameters(model):

    return sum(
        p.numel()
        for p in model.parameters()
    )


@torch.inference_mode()
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--weights",
        type=str,
        required=True,
    )

    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
    )

    args = parser.parse_args()

    torch.manual_seed(42)

    device = torch.device(args.device)

    # -------------------------
    # Original SpyNet
    # -------------------------

    original = SpyNet(
        load_path=args.weights,
    ).to(device).eval()

    # -------------------------
    # Equivalent FlexibleSpyNet
    # -------------------------

    flexible = FlexibleSpyNet.from_spynet(
        original,
        start_level=0,
        end_level=5,
    ).eval()

    print("=" * 70)
    print("FULL SPYNET EQUIVALENCE")
    print("=" * 70)

    print(
        "Original parameters:",
        count_parameters(original),
    )

    print(
        "Flexible parameters:",
        count_parameters(flexible),
    )

    sizes = [
        (64, 64),
        (96, 96),
        (128, 128),
        (65, 97),
        (180, 320),
        (256, 256),
    ]

    for h, w in sizes:

        ref = torch.rand(
            1, 3, h, w,
            device=device,
        )

        supp = torch.rand_like(ref)

        flow_original = original(
            ref,
            supp,
        )

        flow_flexible = flexible(
            ref,
            supp,
        )

        diff = (
            flow_original
            - flow_flexible
        ).abs()

        print(
            f"{h:4d}x{w:<4d} "
            f"max_diff={diff.max().item():.8e} "
            f"mean_diff={diff.mean().item():.8e}"
        )

        torch.testing.assert_close(
            flow_original,
            flow_flexible,
            rtol=1e-5,
            atol=1e-6,
        )

    print("\nFull equivalence tests passed.")

    # -------------------------
    # Reduced variants
    # -------------------------

    print("\n" + "=" * 70)
    print("REDUCED VARIANTS")
    print("=" * 70)

    variants = [
        ("full", 0, 5, 1),
        ("half", 0, 4, 1),
        ("quarter", 0, 3, 1),
        ("eighth", 0, 2, 1),
        ("half_4l", 1, 4, 1),
        ("half_3l", 2, 4, 1),
        ("quarter_3l", 1, 3, 1),
        ("quarter_2l", 2, 3, 1),
        ("external_half", 0, 5, 2),
        ("external_quarter", 0, 5, 4),
    ]

    for name, start, end, ds in variants:

        model = FlexibleSpyNet.from_spynet(
            original,
            start_level=start,
            end_level=end,
            input_downsample=ds,
        ).eval()

        for h, w in [
            (16, 16),
            (32, 32),
            (64, 64),
            (65, 97),
            (180, 320),
        ]:

            ref = torch.rand(
                1, 3, h, w,
                device=device,
            )

            supp = torch.rand_like(ref)

            flow = model(
                ref,
                supp,
            )

            assert flow.shape == (
                1, 2, h, w
            )

            assert torch.isfinite(
                flow
            ).all()

        print(
            f"{name:<22} "
            f"levels={str(model.active_levels):<20} "
            f"params={count_parameters(model):>10,} "
            f"nominal_ds={model.nominal_flow_downsample}"
        )

    # -------------------------
    # Flow scaling tests
    # -------------------------

    print("\n" + "=" * 70)
    print("FLOW RESIZING")
    print("=" * 70)

    flow = torch.zeros(
        1, 2, 32, 32,
        device=device,
    )

    flow[:, 0] = 2.0
    flow[:, 1] = -3.0

    resized = FlexibleSpyNet.resize_flow(
        flow,
        size=(64, 128),
    )

    torch.testing.assert_close(
        resized[:, 0],
        torch.full_like(
            resized[:, 0], 8.0
        ),
    )

    torch.testing.assert_close(
        resized[:, 1],
        torch.full_like(
            resized[:, 1], -6.0
        ),
    )

    print("Flow scaling test passed.")
    
    # -------------------------
    # Generalized pyramid tests
    # -------------------------

    print("\n" + "=" * 70)
    print("GENERALIZED PYRAMID TESTS")
    print("=" * 70)

    pyramid_cases = [
        {
            "name": "original_full",
            "levels": [0, 1, 2, 3, 4, 5],
            "mode": "original",
            "ds": 1,
            "expected": [2, 4, 8, 16, 32, 64],
        },
        {
            "name": "original_half",
            "levels": [0, 1, 2, 3, 4],
            "mode": "original",
            "ds": 1,
            "expected": [2, 4, 8, 16, 32],
        },
        {
            "name": "compact_half_4l_coarse",
            "levels": [0, 1, 2, 3],
            "mode": "compact",
            "ds": 2,
            "expected": [4, 8, 16, 32],
        },
        {
            "name": "compact_half_4l_fine",
            "levels": [0, 3, 4, 5],
            "mode": "compact",
            "ds": 2,
            "expected": [4, 8, 16, 32],
        },
        {
            "name": "compact_half_3l",
            "levels": [0, 4, 5],
            "mode": "compact",
            "ds": 2,
            "expected": [8, 16, 32],
        },
        {
            "name": "compact_half_2l",
            "levels": [0, 5],
            "mode": "compact",
            "ds": 2,
            "expected": [16, 32],
        },
        {
            "name": "original_nonconsecutive",
            "levels": [0, 3, 4, 5],
            "mode": "original",
            "ds": 1,
            "expected": [2, 16, 32, 64],
        },
        {
            "name": "compact_quarter_3l",
            "levels": [0, 4, 5],
            "mode": "compact",
            "ds": 4,
            "expected": [4, 8, 16],
        },
        {
            "name": "compact_single_module",
            "levels": [0],
            "mode": "compact",
            "ds": 4,
            "expected": [16],
        },
    ]

    for case in pyramid_cases:

        model = FlexibleSpyNet.from_spynet(
            original,
            active_levels=case["levels"],
            pyramid_mode=case["mode"],
            input_downsample=case["ds"],
            alignment_mode="adaptive",
        ).eval()

        ref = torch.rand(
            1, 3, 64, 64,
            device=device,
        )

        supp = torch.rand_like(ref)

        # Capture actual spatial dimensions received
        # by each active BasicModule.

        observed = []

        def capture_shape(module, inputs):
            observed.append(
                tuple(inputs[0].shape[-2:])
            )

        handles = [
            model.basic_module[str(level)]
            .register_forward_pre_hook(capture_shape)
            for level in model.active_levels
        ]

        try:

            flow = model(ref, supp)

        finally:

            for handle in handles:
                handle.remove()

        expected = [
            (size, size)
            for size in case["expected"]
        ]

        assert observed == expected, (
            f"{case['name']}: "
            f"expected {expected}, "
            f"got {observed}"
        )

        assert flow.shape == (1, 2, 64, 64)

        assert torch.isfinite(flow).all()

        # Verify that all selected pretrained
        # parameters are preserved exactly.

        original_state = original.state_dict()

        for key, tensor in model.state_dict().items():

            if key in original_state:

                torch.testing.assert_close(
                    tensor,
                    original_state[key],
                    rtol=0,
                    atol=0,
                )

        print(
            f"{case['name']:<30} "
            f"shapes={str(observed):<55} "
            f"params={count_parameters(model):>10,}"
        )

    print("\nGeneralized pyramid tests passed.")
    
    compact_full = FlexibleSpyNet.from_spynet(
        original,
        active_levels=[0, 1, 2, 3, 4, 5],
        pyramid_mode="compact",
        alignment_mode="adaptive",
    ).eval()

    ref = torch.rand(
        1, 3, 128, 128,
        device=device,
    )

    supp = torch.rand_like(ref)

    torch.testing.assert_close(
        original(ref, supp),
        compact_full(ref, supp),
        rtol=1e-5,
        atol=1e-6,
    )

    print("Compact full equivalence passed.")

    print("\nAll tests passed.")


if __name__ == "__main__":
    main()