"""Benchmark frozen LR optical-flow modules (RGB [0,1] -> B,2,H,W in LR pixels).

Run from your project root (with models/ on the Python import path).
All RAFT variants use models.RAFT.Model, including its internal FlexibleRAFTSmall.
SEA-RAFT is optional and uses PTLFlow pretrained checkpoints.
"""
from __future__ import annotations

import csv
import gc
import json
import re
import time
from argparse import ArgumentParser
from datetime import datetime, timezone
from importlib import import_module, metadata
from pathlib import Path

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


def import_class(spec: str):
    module, cls = spec.split(":", 1)
    return getattr(import_module(module), cls)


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


def warp(src, flow):
    """Backward sampling: flow(ref,img) maps each reference pixel into source."""
    h, w = src.shape[-2:]
    y, x = torch.meshgrid(torch.arange(h, device=src.device, dtype=flow.dtype),
                          torch.arange(w, device=src.device, dtype=flow.dtype), indexing="ij")
    x, y = x + flow[:, 0], y + flow[:, 1]
    valid = (x >= 0) & (x <= w - 1) & (y >= 0) & (y <= h - 1)
    grid = torch.stack((2 * x / max(w - 1, 1) - 1, 2 * y / max(h - 1, 1) - 1), dim=-1)
    warped = F.grid_sample(src, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
    return warped, valid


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


def get_pairs(args):
    if args.seq_dir:
        if args.ref or args.img:
            raise ValueError("Use either --seq_dir or --ref and --img.")
        paths = sorted(p for p in Path(args.seq_dir).iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith("."))
        pairs = list(zip(paths, paths[args.frame_gap:]))
    elif args.ref and args.img:
        pairs = [(Path(args.ref), Path(args.img))]
    else:
        raise ValueError("Use --seq_dir or both --ref and --img.")
    if args.max_pairs is not None:
        pairs = pairs[:args.max_pairs]
    if not pairs:
        raise ValueError("No frame pairs found.")
    return pairs


def make_samples(args):
    """Store only paths and crop coordinates, reused exactly for every method."""
    rng = np.random.default_rng(args.seed)
    samples = []
    for i, (a, b) in enumerate(get_pairs(args)):
        h, w = read_img(a).shape[-2:]
        if read_img(b).shape[-2:] != (h, w):
            raise ValueError(f"Different shapes: {a} and {b}")
        size = args.crop_size
        if size and (size > min(h, w)):
            raise ValueError(f"Crop {size} exceeds image {h}x{w}: {a}")
        ch, cw = (size, size) if size else (h, w)
        if min(ch, cw) < 2 or args.border * 2 >= min(ch, cw):
            raise ValueError("Crop too small for the chosen border.")
        for j in range(args.crops_per_pair if size else 1):
            y, x = int(rng.integers(h - ch + 1)), int(rng.integers(w - cw + 1))
            samples.append(dict(pair=f"{i:05d}_{a.stem}_to_{b.stem}_{j:02d}",
                                ref=str(a), img=str(b), crop=[y, x, ch, cw], metrics={}))
    return samples


def read_sample(row, device):
    y, x, h, w = row["crop"]
    return tuple(read_img(Path(row[key]))[..., y:y+h, x:x+w].contiguous().to(device)
                 for key in ("ref", "img"))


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


def summarize(samples, methods):
    summary = {}
    for method in methods:
        vals = [row["metrics"][method] for row in samples if method in row["metrics"]]
        if not vals:
            continue
        stats = {"samples": len(vals)}
        for key in vals[0]:
            v = [x[key] for x in vals if x[key] is not None]
            stats[key + "_mean"] = float(np.mean(v)) if v else None
            stats[key + "_std"] = float(np.std(v)) if v else None
            if key in VRAM_KEYS:
                stats[key + "_max"] = float(max(v)) if v else None
        summary[method] = stats
    return summary


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ref")
    parser.add_argument("--img")
    parser.add_argument("--seq_dir")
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
    args = parser.parse_args()
    if (args.crop_size < 0 or args.border < 0 or args.crops_per_pair < 1 or
        args.frame_gap < 1 or args.raft_updates < 1 or args.warmup < 0 or
        args.sea_min_size < 1 or (args.sea_updates is not None and args.sea_updates < 1) or
        (args.max_pairs is not None and args.max_pairs < 1)):
        parser.error("Invalid numeric argument.")
    custom = json.loads(args.custom_models.read_text()) if args.custom_models else {}
    if not isinstance(custom, dict) or set(custom) & (set(BUILTINS) | {"no_flow"}):
        parser.error("Custom model names must be distinct from built-ins.")
    methods = list(dict.fromkeys(args.models))
    for name in methods:
        if name not in set(BUILTINS) | set(custom) or not re.fullmatch(r"[A-Za-z0-9_-]+", name):
            parser.error(f"Unknown/invalid model: {name}; built-ins: {', '.join(BUILTINS)}")
    if "flexible_8" in methods:
        print("Note: flexible_8 is an alias for raft_small in models.RAFT.Model (factor=8).")
    samples = make_samples(args)
    out = Path(args.output_dir) / datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    versions = {}
    for package in ("torch", "torchvision", "ptlflow", "basicsr", "scikit-image"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    config = dict(args=vars(args) | {"custom_models": str(args.custom_models) if args.custom_models else None},
                  versions=versions, models={}, device_name=(torch.cuda.get_device_name(args.device)
                  if torch.device(args.device).type == "cuda" else "CPU"))
    config["memory_measurement"] = {
        "unit": "MiB (2**20 bytes)",
        "peak_allocated": "PyTorch CUDA allocated peak during model forward after warmup",
        "incremental": "Peak allocated minus loaded-model/process baseline and both input tensors",
        "peak_reserved": "PyTorch CUDA caching allocator reserved peak; not live tensor usage",
        "excludes": "External warping, metric computation, visualization, cold-start maximum",
        "summary": "Mean, population standard deviation and maximum over measured forwards",
    }
    dump(out / "config.json", config)

    with torch.inference_mode():
        for name in ["no_flow", *methods]:
            model = None
            print(f"=== {name} ({len(samples)} samples) ===", flush=True)
            resident_bytes = None
            if name != "no_flow":
                model, details = load_model(name, args, custom)
                sync(args.device)
                if torch.device(args.device).type == "cuda":
                    resident_bytes = torch.cuda.memory_allocated(args.device)

                config["models"][name] = dict(
                    details=details,
                    parameters=sum(p.numel() for p in model.parameters()),
                    parameter_mib=sum(tensor_bytes(p) for p in model.parameters()) / MIB,
                    buffer_mib=sum(tensor_bytes(b) for b in model.buffers()) / MIB,
                    resident_allocated_mib=(
                        resident_bytes / MIB if resident_bytes is not None else None
                    ),
                )
                dump(out / "config.json", config)
            warmed_shapes = set()
            for row in samples:
                ref, img = read_sample(row, args.device)
                shape = tuple(ref.shape)
                if model is None:
                    flow = ref.new_zeros((1, 2, *ref.shape[-2:]))
                    latency = None
                    memory = dict.fromkeys(VRAM_KEYS, None)
                else:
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
                vals = measure(ref, warped, valid, args.border)
                vals["latency_ms"] = latency
                vals.update(memory)
                vals["flow_magnitude"] = float(flow.norm(dim=1).mean())
                row["metrics"][name] = vals
                if args.save_visuals or (args.ref and args.img):
                    save_visuals(out / row["pair"], name, ref, img, flow, warped, valid)
                # Do not keep an earlier pair's tensors alive during the next forward.
                del flow, warped, valid, ref, img
            dump(out / "metrics_per_pair.json", samples)
            del model
            gc.collect()
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

    summary = summarize(samples, ["no_flow", *methods])
    # Include model sizes in both summary formats, not only config.json.
    for name, stats in summary.items():
        info = config["models"].get(name, {})
        stats["parameters"] = info.get("parameters", 0)
        stats["parameter_mib"] = info.get("parameter_mib", 0.0)
        stats["buffer_mib"] = info.get("buffer_mib", 0.0)
        stats["resident_allocated_mib"] = info.get("resident_allocated_mib")
    dump(out / "metrics_summary.json", summary)
    with (out / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["model", *next(iter(summary.values())).keys()]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows({"model": name, **vals} for name, vals in summary.items())

    def fmt(value):
        return "—" if value is None else f"{value:.2f}"

    print(f"\n{'MODEL':18} {'PSNR':>9} {'PSNR_INT':>10} {'MAE':>9} {'VALID %':>9} "
          f"{'ms':>10} {'PARAMS M':>10} {'WEIGHTS MiB':>12} {'PEAK MiB':>10} {'EXTRA MiB':>10}")

    for name, v in sorted(summary.items(), key=lambda x: x[1]["psnr_interior_mean"], reverse=True):
        ms = v["latency_ms_mean"]
        print(f"{name:18} {v['psnr_mean']:9.3f} {v['psnr_interior_mean']:10.3f} "
              f"{v['mae_mean']:9.5f} {100*v['valid_fraction_mean']:9.2f} "
              f"{ms if ms is not None else float('nan'):10.3f} "
              f"{v['parameters']/1e6:10.3f} {v['parameter_mib']:12.2f} "
              f"{fmt(v['vram_peak_allocated_mib_max']):>10} "
              f"{fmt(v['vram_incremental_mib_max']):>10}")
    print(f"Results: {out}")


if __name__ == "__main__":
    main()
