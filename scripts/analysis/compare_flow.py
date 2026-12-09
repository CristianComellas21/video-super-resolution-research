"""Benchmark frozen LR optical-flow models (RGB [0,1], flow in LR pixels).

Run from your project root (with models/ on the Python import path).
All RAFT variants use models.RAFT.Model, including its internal FlexibleRAFTSmall.
SEA-RAFT is optional and uses PTLFlow pretrained checkpoints.

Common-mask evaluation is performed after the isolated, model-major benchmark.
Optionally sweep flow scales without running the networks again.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import re
import time
from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib import import_module, metadata
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
import torch.nn.functional as F
from skimage import io as skio
from skimage.util import img_as_float32
from torch import nn

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BUILTINS = (
    "spynet", "raft_large", "raft_small",
    "flexible_8", "flexible_4", "flexible_2",
    "sea_raft_s", "sea_raft_m", "sea_raft_l",
    "flexible_4_ondemand",
    "flexible_2_ondemand",
)


# ---------------------------------------------------------------------------
# Model adapters and loading
# ---------------------------------------------------------------------------

def import_class(spec: str):
    module, cls = spec.split(":", 1)
    return getattr(import_module(module), cls)


def resize_pair(a, b, minimum: int, multiple: int, policy: str):
    """Return inputs, pre-padding shape and scale in each axis."""
    h, w = a.shape[-2:]
    if policy == "resize" and min(h, w) < minimum:
        scale = max(1.0, minimum / min(h, w))
        wh, ww = round(h * scale), round(w * scale)
        a = F.interpolate(a, size=(wh, ww), mode="bilinear", align_corners=False)
        b = F.interpolate(b, size=(wh, ww), mode="bilinear", align_corners=False)
    else:
        wh, ww = h, w
    ph = max(wh, minimum)
    pw = max(ww, minimum)
    ph += (-ph) % multiple
    pw += (-pw) % multiple
    pad = (0, pw - ww, 0, ph - wh)
    if any(pad):
        a, b = F.pad(a, pad, mode="replicate"), F.pad(b, pad, mode="replicate")
    return a, b, (wh, ww), (ww / w, wh / h)


def restore_flow(flow, original_hw, work_hw, scales):
    wh, ww = work_hw
    flow = flow[..., :wh, :ww]
    if work_hw != original_hw:
        flow = F.interpolate(flow, size=original_hw, mode="bilinear", align_corners=False)
        flow = flow / flow.new_tensor(scales).view(1, 2, 1, 1)
    return flow


class SEARAFTAdapter(nn.Module):
    def __init__(self, name, args):
        super().__init__()
        try:
            import ptlflow
        except ImportError as exc:
            raise RuntimeError("SEA-RAFT requiere PTLFlow: instala ptlflow en tu entorno.") from exc
        # Let PTLFlow construct the named variant with its official iteration defaults.
        self.net = ptlflow.get_model(name, ckpt_path=args.sea_checkpoint)
        if args.sea_updates is not None:
            if not hasattr(self.net, "iters"):
                raise RuntimeError("This PTLFlow version does not expose the iters attribute.")
            self.net.iters = args.sea_updates
        self.policy = args.small_input_policy
        self.minimum = args.sea_min_size
        self.details = dict(weights=args.sea_checkpoint, checkpoint_model=name,
                            updates=getattr(self.net, "iters", None), factor=8,
                            minimum=self.minimum, policy=self.policy)

    def forward(self, ref, img):
        hw = ref.shape[-2:]
        a, b, work, scales = resize_pair(ref, img, self.minimum, 8, self.policy)
        # PTLFlow's dictionary interface expects BGR [0,1], not torchvision's RGB [-1,1].
        inputs = {"images": torch.stack((a.flip(1), b.flip(1)), dim=1)}
        flow = self.net(inputs)["flows"][:, 0]
        return restore_flow(flow, hw, work, scales)


def load_model(name, args, custom):
    if name in custom:
        spec = custom[name]
        model = import_class(spec["class"])(**spec.get("kwargs", {}))
        details = spec
    elif name == "spynet":
        from basicsr.archs.spynet_arch import SpyNet
        model = SpyNet(str(Path(args.spynet)))
        details = {"checkpoint": args.spynet}
    elif name.startswith(("raft_", "flexible_")):
        from models.RAFT import Model as RAFT

        size = "large" if name == "raft_large" else "small"
        on_demand = name.endswith("_ondemand")
        factor = (
            int(name.split("_")[1])
            if name.startswith("flexible_")
            else 8
        )
        model = RAFT(
            size=size,
            downsample_factor=factor,
            num_flow_updates=args.raft_updates,
            custom_path=None,
            force_fp32=True,
            corr_backend="on_demand" if on_demand else "all_pairs",
            corr_chunk_size=args.corr_chunk_size,
        )
        # The project wrapper owns all preprocessing, padding, resize,
        # flow-unit correction and the choice of internal architecture.
        details = {
            "class": "models.RAFT:Model",
            "size": size,
            "downsample_factor": factor,
            "num_flow_updates": args.raft_updates,
            "custom_path": None,
            "weights": "torchvision DEFAULT",
            "force_fp32": True,
            "min_height": model.min_height,
            "min_width": model.min_width,
            "implementation": (
                "torchvision RAFT" if factor == 8
                else "models.FlexibleRAFTSmall:Model"
            ),
            "corr_backend": "on_demand" if on_demand else "all_pairs",
            "corr_chunk_size": args.corr_chunk_size if on_demand else None,
        }
    elif name.startswith("sea_raft_"):
        model = SEARAFTAdapter(name, args)
        details = model.details
    else:
        raise ValueError(f"Unknown model: {name}")
    return model.to(args.device).eval().requires_grad_(False), details


# ---------------------------------------------------------------------------
# Warping, metrics and visualizations
# ---------------------------------------------------------------------------

def warp(src, flow):
    """Backward sampling: flow(ref,img) maps each reference pixel into source."""
    h, w = src.shape[-2:]
    x, y = sampling_coordinates(flow)
    valid = coordinates_in_bounds(x, y, h, w)
    grid = torch.stack(
        (2 * x / max(w - 1, 1) - 1, 2 * y / max(h - 1, 1) - 1),
        dim=-1,
    )
    warped = F.grid_sample(
        src, grid, mode="bilinear",
        padding_mode="zeros", align_corners=True,
    )
    return warped, valid


def sampling_coordinates(flow):
    """Reference coordinates plus forward flow (reference -> source)."""
    h, w = flow.shape[-2:]
    y, x = torch.meshgrid(
        torch.arange(h, device=flow.device, dtype=flow.dtype),
        torch.arange(w, device=flow.device, dtype=flow.dtype),
        indexing="ij",
    )
    return x + flow[:, 0], y + flow[:, 1]


def coordinates_in_bounds(x, y, h, w):
    return (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)


def flow_valid_mask(flow):
    h, w = flow.shape[-2:]
    x, y = sampling_coordinates(flow)
    return coordinates_in_bounds(x, y, h, w)


def errors(ref, pred, mask=None):
    diff = (ref - pred).abs()
    if mask is not None:
        diff = diff.permute(0, 2, 3, 1)[mask]
    if diff.numel() == 0:
        return None, None
    return float(diff.mean()), float(-10 * np.log10(max(float(diff.square().mean()), 1e-12)))


def measure(ref, warped, valid, border):
    a, p = errors(ref, warped)
    av, pv = errors(ref, warped, valid)
    if border == 0:
        ai, pi = a, p
    else:
        ai, pi = errors(ref[..., border:-border, border:-border], warped[..., border:-border, border:-border])
    return dict(mae=a, psnr=p, mae_valid=av, psnr_valid=pv,
                valid_fraction=float(valid.float().mean()), mae_interior=ai, psnr_interior=pi)


def save_img(path, t):
    arr = (t.detach().clamp(0, 1).squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    skio.imsave(str(path), arr, check_contrast=False)


def save_visuals(folder, name, ref, img, flow, warped, valid):
    from torchvision.utils import flow_to_image
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "ref.png").exists():
        save_img(folder / "ref.png", ref)
        save_img(folder / "img.png", img)
    save_img(folder / f"warped_{name}.png", warped)
    save_img(folder / f"diff_{name}.png", (warped - ref).abs().mean(1, keepdim=True).repeat(1, 3, 1, 1))
    save_img(folder / f"valid_{name}.png", valid[:, None].float().repeat(1, 3, 1, 1))
    color = flow_to_image(flow.detach().cpu()).squeeze(0).permute(1, 2, 0).numpy()
    skio.imsave(str(folder / f"flow_{name}.png"), color, check_contrast=False)
    np.save(folder / f"flow_{name}.npy", flow.squeeze(0).detach().cpu().numpy())


# ---------------------------------------------------------------------------
# Reproducible sample selection
# ---------------------------------------------------------------------------

def read_img(path: Path) -> torch.Tensor:
    img = skio.imread(str(path))
    if img.ndim == 2:
        img = np.repeat(img[:, :, None], 3, axis=2)
    if img.ndim != 3 or img.shape[2] not in (1, 3, 4):
        raise ValueError(f"Unsupported image shape {img.shape}: {path}")
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    img = img_as_float32(img[:, :, :3])
    if not np.isfinite(img).all() or img.min() < 0 or img.max() > 1:
        raise ValueError(f"Expected image values in [0,1]: {path}")
    return torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).unsqueeze(0)


def get_pairs(args):
    """Return pairs without ever joining frames from different sequences."""
    directories = getattr(args, "seq_dirs", None) or (
        [args.seq_dir] if args.seq_dir else []
    )
    if directories:
        if args.ref or args.img:
            raise ValueError("Use sequence directories or --ref and --img.")
        pairs = []
        for directory in directories:
            paths = sorted(
                p for p in Path(directory).iterdir()
                if p.is_file()
                and p.suffix.lower() in IMAGE_SUFFIXES
                and not p.name.startswith(".")
            )
            sequence_pairs = list(zip(paths, paths[args.frame_gap:]))
            if not sequence_pairs:
                raise ValueError(f"No frame pairs found in {directory}.")
            pairs.extend(sequence_pairs[:args.max_pairs])
    elif args.ref and args.img:
        pairs = [(Path(args.ref), Path(args.img))]
    else:
        raise ValueError("Use --seq_dir, --seq_dirs or both --ref and --img.")
    return pairs


def make_samples(args):
    """Use the same paths and crop coordinates for every model.

    Reset the crop RNG per sequence, so a multi-sequence execution uses
    the same crops as separate executions with the same seed.
    """
    samples = []
    previous_directory = None
    pair_index = 0
    for a, b in get_pairs(args):
        if a.parent != previous_directory:
            rng = np.random.default_rng(args.seed)
            previous_directory = a.parent
            pair_index = 0

        h, w = read_img(a).shape[-2:]
        if read_img(b).shape[-2:] != (h, w):
            raise ValueError(f"Different shapes: {a} and {b}")
        size = args.crop_size
        if size and size > min(h, w):
            raise ValueError(f"Crop {size} exceeds image {h}x{w}: {a}")
        ch, cw = (size, size) if size else (h, w)
        if min(ch, cw) < 2 or args.border * 2 >= min(ch, cw):
            raise ValueError("Crop too small for the chosen border.")

        for j in range(args.crops_per_pair if size else 1):
            y = int(rng.integers(h - ch + 1))
            x = int(rng.integers(w - cw + 1))
            pair = f"{pair_index:05d}_{a.stem}_to_{b.stem}_{j:02d}"
            if getattr(args, "seq_dirs", None):
                # Include a unique global sample index for visual folders.
                pair = f"{len(samples):06d}_{a.parent.name}_{pair}"
            samples.append({
                "pair": pair,
                "sequence": a.parent.name,
                "sequence_dir": str(a.parent),
                "ref": str(a),
                "img": str(b),
                "crop": [y, x, ch, cw],
                "metrics": {},
            })
        pair_index += 1
    return samples


def read_sample(row, device):
    y, x, h, w = row["crop"]
    return tuple(read_img(Path(row[key]))[..., y:y+h, x:x+w].contiguous().to(device)
                 for key in ("ref", "img"))


# ---------------------------------------------------------------------------
# Isolated model-forward measurement
# ---------------------------------------------------------------------------

def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


MIB = 1024 ** 2
VRAM_KEYS = (
    "vram_peak_allocated_mib",
    "vram_incremental_mib",
    "vram_peak_reserved_mib",
)


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


def measure_forward(model, ref, img, device, resident_bytes):
    """Measure the model forward only, excluding the external warp and metrics.

    The incremental baseline is the loaded model before warmup + both inputs.
    Persistent inference caches created by warmup therefore count as extra VRAM.
    """
    use_cuda = torch.device(device).type == "cuda"
    sync(device)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    flow = model(ref, img)
    sync(device)
    latency_ms = (time.perf_counter() - start) * 1000

    memory = dict.fromkeys(VRAM_KEYS, None)
    if use_cuda:
        peak = torch.cuda.max_memory_allocated(device)
        baseline = resident_bytes + tensor_bytes(ref) + tensor_bytes(img)
        memory = {
            "vram_peak_allocated_mib": peak / MIB,
            "vram_incremental_mib": max(0, peak - baseline) / MIB,
            "vram_peak_reserved_mib": torch.cuda.max_memory_reserved(device) / MIB,
        }
    return flow, latency_ms, memory


def check_flow(flow, ref):
    expected = (ref.shape[0], 2, *ref.shape[-2:])
    if not isinstance(flow, torch.Tensor) or tuple(flow.shape) != expected:
        raise RuntimeError(f"Expected tensor flow {expected}, got {getattr(flow, 'shape', type(flow))}")
    if not torch.isfinite(flow).all():
        raise RuntimeError("Flow contains NaN/Inf.")


# ---------------------------------------------------------------------------
# Aggregation and output
# ---------------------------------------------------------------------------

def aggregate(rows):
    stats = {"samples": len(rows)}
    keys = dict.fromkeys(key for row in rows for key in row)
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        stats[key + "_mean"] = float(np.mean(values)) if values else None
        stats[key + "_std"] = float(np.std(values)) if values else None
        if key in VRAM_KEYS:
            stats[key + "_max"] = float(max(values)) if values else None
        if key in ("psnr_common", "psnr_valid", "psnr_sweep"):
            stats[key + "_count"] = len(values)
    return stats


def summarize(samples, methods):
    return {
        method: aggregate([
            row["metrics"][method] for row in samples
            if method in row["metrics"]
        ])
        for method in methods
    }


def dump(path, data):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fmt(value, decimals=3):
    return "—" if value is None else f"{value:.{decimals}f}"


def print_summary(summary, sort_by):
    """Separate photometric metrics from runtime and memory measurements."""
    columns = [
        ("PSNR", "psnr_mean", 3, 10),
        ("PSNR_INT", "psnr_interior_mean", 3, 10),
        ("PSNR_VALID", "psnr_valid_mean", 3, 11),
        ("PSNR_COMMON", "psnr_common_mean", 3, 12),
        ("MAE", "mae_mean", 5, 10),
        ("MAE_COMMON", "mae_common_mean", 5, 11),
        ("VALID %", "valid_fraction_mean", 2, 9),
        ("COMMON %", "common_fraction_mean", 2, 9),
        ("FLOW_MAG", "flow_magnitude_mean", 4, 10),
    ]
    sort_key = {
        "common": "psnr_common_mean",
        "valid": "psnr_valid_mean",
        "interior": "psnr_interior_mean",
        "global": "psnr_mean",
    }[sort_by]
    ordered = sorted(
        summary.items(),
        key=lambda item: (
            item[1].get(sort_key) is not None,
            item[1].get(sort_key) or 0.0,
        ),
        reverse=True,
    )
    width = max(18, max(map(len, summary)))
    print("\n=== ALIGNMENT (PSNR in dB; flow in LR pixels) ===")
    print(f"{'MODEL':<{width}} " + " ".join(
        f"{label:>{w}}" for label, _, _, w in columns
    ))
    for name, stats in ordered:
        values = []
        for label, key, decimals, w in columns:
            val = stats.get(key)
            if val is not None and label.endswith("%"):
                val *= 100
            values.append(f"{fmt(val, decimals):>{w}}")
        print(f"{name:<{width}} " + " ".join(values))

    print("\n=== COST (isolated forward; memory in MiB) ===")
    print(
        f"{'MODEL':<{width}} {'ms':>10} {'PARAMS M':>10} "
        f"{'WEIGHTS':>10} {'PEAK':>10} {'EXTRA':>10}"
    )
    for name, stats in ordered:
        print(
            f"{name:<{width}} {fmt(stats['latency_ms_mean']):>10} "
            f"{stats['parameters']/1e6:10.3f} "
            f"{stats['parameter_mib']:10.2f} "
            f"{fmt(stats['vram_peak_allocated_mib_max'], 2):>10} "
            f"{fmt(stats['vram_incremental_mib_max'], 2):>10}"
        )

# ---------------------------------------------------------------------------
# Benchmark: one loaded model at a time; temporary CPU/disk flow cache
# ---------------------------------------------------------------------------

def cache_path(cache, name, index):
    return cache / name / f"{index:06d}.npy"


@torch.inference_mode()
def benchmark_model(name, samples, args, custom, config, out, cache):
    print(f"=== {name} ({len(samples)} samples) ===", flush=True)
    model = None
    resident_bytes = None
    if name != "no_flow":
        model, details = load_model(name, args, custom)
        sync(args.device)
        if torch.device(args.device).type == "cuda":
            resident_bytes = torch.cuda.memory_allocated(args.device)
        config["models"][name] = {
            "details": details,
            "parameters": sum(p.numel() for p in model.parameters()),
            "parameter_mib": sum(tensor_bytes(p) for p in model.parameters()) / MIB,
            "buffer_mib": sum(tensor_bytes(b) for b in model.buffers()) / MIB,
            "resident_allocated_mib": (
                resident_bytes / MIB if resident_bytes is not None else None
            ),
        }
        dump(out / "config.json", config)
    if name != "no_flow":
        (cache / name).mkdir()
    warmed_shapes = set()

    for index, row in enumerate(samples):
        ref, img = read_sample(row, args.device)
        if model is None:
            flow = ref.new_zeros((1, 2, *ref.shape[-2:]))
            latency = None
            memory = dict.fromkeys(VRAM_KEYS, None)
        else:
            shape = tuple(ref.shape)
            if shape not in warmed_shapes:
                for _ in range(args.warmup):
                    model(ref, img)
                sync(args.device)
                warmed_shapes.add(shape)
            flow, latency, memory = measure_forward(
                model, ref, img, args.device, resident_bytes
            )

        check_flow(flow, ref)
        warped, valid = warp(img, flow)
        metrics = measure(ref, warped, valid, args.border)
        metrics.update(latency_ms=latency, **memory)
        metrics["flow_magnitude"] = float(flow.norm(dim=1).mean())
        row["metrics"][name] = metrics

        # No GPU tensors from other models or samples survive the forward.
        # Save native flows once; the comparison stage needs no model reload.
        if name != "no_flow":
            np.save(cache_path(cache, name, index),
                    flow.detach().float().cpu().numpy(), allow_pickle=False)
        if args.save_visuals or (args.ref and args.img):
            save_visuals(out / row["pair"], name, ref, img, flow, warped, valid)

        del flow, warped, valid, ref, img

    dump(out / "metrics_per_pair.json", samples)
    del model
    gc.collect()
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# Shared-support evaluation and optional scale ablation (no model forwards)
# ---------------------------------------------------------------------------

def read_flow(cache, name, index, ref):
    if name == "no_flow":
        return ref.new_zeros((1, 2, *ref.shape[-2:]))
    array = np.load(cache_path(cache, name, index), allow_pickle=False)
    return torch.from_numpy(array).to(device=ref.device, dtype=ref.dtype)


def intersect_masks(flows, scales):
    """Same geometric support for ALL selected models and scales."""
    common = None
    for flow in flows.values():
        for scale in scales:
            mask = flow_valid_mask(flow * scale)
            common = mask if common is None else common & mask
    return common


def masked_metrics(ref, img, flow, mask, suffix):
    warped, _ = warp(img, flow)
    mae, psnr = errors(ref, warped, mask)
    return {f"mae_{suffix}": mae, f"psnr_{suffix}": psnr}


@torch.inference_mode()
def evaluate_common(samples, methods, args, cache, out):
    print("\n=== Shared-mask evaluation (cached flows) ===", flush=True)
    for index, row in enumerate(samples):
        ref, img = read_sample(row, args.device)
        flows = {name: read_flow(cache, name, index, ref) for name in methods}
        common = intersect_masks(flows, [1.0])
        coverage = float(common.float().mean())
        row["common_fraction"] = coverage
        for name, flow in flows.items():
            row["metrics"][name].update(
                masked_metrics(ref, img, flow, common, "common"),
                common_fraction=coverage,
            )
        if args.save_visuals or (args.ref and args.img):
            save_img(out / row["pair"] / "valid_common.png",
                     common[:, None].float().repeat(1, 3, 1, 1))

        if args.flow_scales:
            # One fixed mask across EVERY scale and model, instead of
            # allowing each candidate to select its easiest pixels.
            sweep = intersect_masks(flows, args.flow_scales)
            fraction = float(sweep.float().mean())
            row["scale_metrics"] = {
                name: {
                    str(scale): dict(
                        masked_metrics(ref, img, flow * scale, sweep, "sweep"),
                        sweep_fraction=fraction,
                    )
                    for scale in args.flow_scales
                }
                for name, flow in flows.items()
            }
        if (index + 1) % 100 == 0:
            print(f"  {index + 1}/{len(samples)}", flush=True)

    dump(out / "metrics_per_pair.json", samples)


def save_scale_summary(samples, methods, scales, out):
    if not scales:
        return
    rows = []
    for name in methods:
        for scale in scales:
            stats = aggregate([
                row["scale_metrics"][name][str(scale)]
                for row in samples
            ])
            rows.append({"model": name, "scale": scale, **stats})
    dump(out / "flow_scale_sweep.json", rows)
    write_csv(out / "flow_scale_sweep.csv", rows)
    print("\n=== FLOW SCALE SWEEP (fixed common support) ===")
    width = max(18, max(map(len, methods)))
    lookup = {(row["model"], row["scale"]): row for row in rows}
    print(f"{'MODEL':<{width}} " + " ".join(f"{scale:>8g}" for scale in scales))
    for name in methods:
        scores = [lookup[name, scale]["psnr_sweep_mean"] for scale in scales]
        print(f"{name:<{width}} " + " ".join(f"{fmt(score):>8}" for score in scores))
    print(f"Mean shared sweep coverage: {100 * rows[0]['sweep_fraction_mean']:.2f}%")

# ---------------------------------------------------------------------------
# CLI and orchestration
# ---------------------------------------------------------------------------

def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ref")
    parser.add_argument("--img")
    sequences = parser.add_mutually_exclusive_group()
    sequences.add_argument("--seq_dir", help="Single LR sequence directory")
    sequences.add_argument("--seq_dirs", nargs="+",
                           help="Several LR sequences; --max_pairs applies to each")
    parser.add_argument("--models", nargs="+", default=["spynet", "raft_small", "flexible_4"])
    parser.add_argument("--spynet", default="/home/cristian/phd/super-resolution/code/checkpoints/flow/spynet/spynet_sintel_final-3d2a1287.pth")
    parser.add_argument("--custom_models", type=Path,
                        help='JSON mapping name -> {"class":"module:Class","kwargs":{...}}')
    parser.add_argument("--raft_updates", type=int, default=12)
    parser.add_argument("--sea_updates", type=int, default=None)
    parser.add_argument("--sea_checkpoint", default="sintel", help="PTLFlow checkpoint name or local path")
    parser.add_argument("--sea_min_size", type=int, default=128,
                        help="Conservative minimum spatial extent for SEA-RAFT correlations")
    parser.add_argument("--small_input_policy", choices=["resize", "pad"], default="resize",
                        help="SEA-RAFT only; RAFT uses the project wrapper's native resize policy.")
    parser.add_argument("--crop_size", type=int, default=0, help="0 = whole LR frame; 64 = native LR patch")
    parser.add_argument("--crops_per_pair", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frame_gap", type=int, default=1)
    parser.add_argument("--max_pairs", type=int)
    parser.add_argument("--border", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--save_visuals", action="store_true")
    parser.add_argument("--output_dir", default="./outputs/flow_compare")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--corr_chunk_size",
        type=int,
        default=512,
    )
    parser.add_argument(
        "--flow_scales", nargs="+", type=float, default=None,
        help="Optional scale ablation; 1.0 is automatically included.",
    )
    parser.add_argument(
        "--sort_by", choices=["common", "valid", "interior", "global"],
        default="common", help="Sort alignment table by the selected PSNR.",
    )
    args = parser.parse_args()
    if (
        args.crop_size < 0 or args.border < 0 or args.crops_per_pair < 1
        or args.frame_gap < 1 or args.raft_updates < 1 or args.warmup < 0
        or args.sea_min_size < 1 or args.corr_chunk_size < 1
        or (args.sea_updates is not None and args.sea_updates < 1)
        or (args.max_pairs is not None and args.max_pairs < 1)
    ):
        parser.error("Invalid numeric argument.")
    if args.flow_scales:
        if any(not math.isfinite(s) or s < 0 for s in args.flow_scales):
            parser.error("Flow scales must be finite and nonnegative.")
        args.flow_scales = sorted(set(args.flow_scales + [1.0]))

    custom = json.loads(args.custom_models.read_text()) if args.custom_models else {}
    if not isinstance(custom, dict) or set(custom) & (set(BUILTINS) | {"no_flow"}):
        parser.error("Custom model names must be distinct from built-ins.")
    if args.seq_dirs:
        if len({Path(d).resolve() for d in args.seq_dirs}) != len(args.seq_dirs):
            parser.error("--seq_dirs contains repeated directories.")
    methods = list(dict.fromkeys(args.models))
    for name in methods:
        if name not in set(BUILTINS) | set(custom) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error(f"Unknown/invalid model: {name}; built-ins: {', '.join(BUILTINS)}")
    if "flexible_8" in methods:
        print("Note: flexible_8 is an alias for raft_small in models.RAFT.Model (factor=8).")
    return args, custom, ["no_flow", *methods]


def build_config(args, methods):
    versions = {}
    for package in ("torch", "torchvision", "ptlflow", "basicsr", "scikit-image"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return {
        "args": vars(args) | {
            "custom_models": str(args.custom_models) if args.custom_models else None
        },
        "versions": versions,
        "models": {},
        "device_name": (
            torch.cuda.get_device_name(args.device)
            if torch.device(args.device).type == "cuda" else "CPU"
        ),
        "evaluation": {
            "flow_units": "LR pixels",
            "warp": "bilinear; align_corners=True; zero padding",
            "valid": "predicted source coordinate inside image/crop (not occlusion GT)",
            "common": "intersection of native geometric valid masks of all listed models",
            "common_models": methods,
            "sweep": "intersection over all listed models and tested scales",
            "aggregation": "mean of per-sample metrics; empty masks excluded and counted",
            "psnr_data_range": 1.0,
            "psnr_cap_db": 120,
            "flow_cache": "temporary float32 NPY on disk; removed at completion",
        },
        "memory_measurement": {
            "unit": "MiB (2**20 bytes)",
            "peak_allocated": "PyTorch CUDA allocated peak during model forward after warmup",
            "incremental": "Peak allocated minus loaded-model/process baseline and both input tensors",
            "peak_reserved": "PyTorch CUDA caching allocator reserved peak; not live tensor usage",
            "excludes": "External warping, metrics, visualization, shared-mask stage, cold-start maximum",
            "summary": "Mean, population standard deviation and maximum over measured forwards",
        },
    }


def main():
    args, custom, methods = parse_args()
    samples = make_samples(args)
    out = Path(args.output_dir) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    config = build_config(args, methods)
    dump(out / "config.json", config)

    # Model-major evaluation preserves comparable peak VRAM measurements.
    # Cache flows on disk and remove the temporary directory even on exceptions.
    with TemporaryDirectory(prefix="flow_cache_", dir=out) as directory:
        cache = Path(directory)
        for name in methods:
            benchmark_model(name, samples, args, custom, config, out, cache)
        evaluate_common(samples, methods, args, cache, out)

    summary = summarize(samples, methods)
    for name, stats in summary.items():
        info = config["models"].get(name, {})
        stats.update(
            parameters=info.get("parameters", 0),
            parameter_mib=info.get("parameter_mib", 0.0),
            buffer_mib=info.get("buffer_mib", 0.0),
            resident_allocated_mib=info.get("resident_allocated_mib"),
        )
    dump(out / "metrics_summary.json", summary)
    if args.seq_dirs:
        by_sequence = {}
        for directory in dict.fromkeys(row["sequence_dir"] for row in samples):
            subset = [row for row in samples if row["sequence_dir"] == directory]
            by_sequence[directory] = summarize(subset, methods)
        dump(out / "metrics_by_sequence.json", by_sequence)
        write_csv(out / "metrics_by_sequence.csv", [
            {"sequence_dir": directory, "model": name, **stats}
            for directory, per_model in by_sequence.items()
            for name, stats in per_model.items()
        ])
    write_csv(out / "metrics_summary.csv", [
        {"model": name, **stats} for name, stats in summary.items()
    ])
    print_summary(summary, args.sort_by)
    save_scale_summary(samples, methods, args.flow_scales, out)
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
