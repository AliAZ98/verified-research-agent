"""Machine learning and computer vision utilities: GPU/PyTorch inspection, checkpoint parameter counts, image
dataset inspection and validation, training-log analysis, metrics and experiment comparison.

PyTorch is optional: without it, GPU information comes from `nvidia-smi`, and checkpoint counting supports
.safetensors files (read from their header, no torch needed).
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

from core.exceptions import MissingDependencyError, ToolError
from core.permissions import safe_path
from core.tool_registry import agent_tool
from tools._util import clamp, cut

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp", ".gif"}
MEDICAL_SUFFIXES = {".nii", ".gz", ".dcm", ".mha", ".mhd", ".nrrd", ".npy", ".npz", ".h5"}


@agent_tool(category="local", provider="nvidia-smi", tags=["gpu", "cuda", "vram", "memory", "nvidia", "driver"],
            requires_network=False)
def inspect_gpu() -> str:
    """Shows the NVIDIA GPUs: name, total/used/free memory, utilization, temperature, driver and CUDA version, and
    the processes using GPU memory."""
    if shutil.which("nvidia-smi") is None:
        return "nvidia-smi was not found: no NVIDIA driver on PATH (or no NVIDIA GPU)."
    q = "name,memory.total,memory.used,memory.free,utilization.gpu,temperature.gpu,driver_version"
    out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"], capture_output=True,
                         text=True, timeout=15)
    if out.returncode:
        raise ToolError(f"nvidia-smi failed: {out.stderr.strip()[:200]}")
    lines = []
    for i, row in enumerate(out.stdout.strip().splitlines()):
        name, total, used, free, util, temp, driver = [x.strip() for x in row.split(",")]
        lines.append(f"GPU {i}: {name} — memory {used}/{total} MiB used, {free} MiB free; utilization {util}%; "
                     f"{temp}°C; driver {driver}")
    header = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=15).stdout
    cuda = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", header)
    lines.append(f"Highest CUDA version the driver supports: {cuda.group(1) if cuda else 'unknown'}")
    procs = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=15).stdout.strip()
    rows = [r for r in procs.splitlines() if "Insufficient Permissions" not in r]
    lines.append("Compute processes: " + ("; ".join(rows[:8]) if rows else "none listed (Windows often hides them)"))
    return "\n".join(lines)


@agent_tool(category="local", provider="torch", tags=["pytorch", "torch", "cuda", "environment", "cudnn", "gpu",
            "versions"], requires_network=False)
def inspect_pytorch_environment() -> str:
    """Reports the Python ML environment: Python, PyTorch, torchvision, CUDA/cuDNN builds, GPU visibility from
    PyTorch, bf16 support, and versions of numpy, transformers, timm, MONAI, nnU-Net, scikit-learn and OpenCV."""
    import platform
    import sys
    from importlib.metadata import PackageNotFoundError, version

    lines = [f"Python {sys.version.split()[0]} on {platform.system()} {platform.release()} ({sys.executable})"]
    pkgs = ["torch", "torchvision", "numpy", "transformers", "timm", "monai", "nnunetv2", "scikit-learn",
            "opencv-python", "segmentation-models-pytorch", "accelerate", "bitsandbytes"]
    found = []
    for p in pkgs:
        try:
            found.append(f"{p} {version(p)}")
        except PackageNotFoundError:
            pass
    lines.append("Installed: " + (", ".join(found) or "none of the usual ML packages"))
    if importlib.util.find_spec("torch") is None:
        lines.append("PyTorch is not installed in this environment. For CUDA 12.x wheels see "
                     "https://pytorch.org/get-started/locally/ (docs/model_configuration.md).")
        return "\n".join(lines)
    import torch

    lines.append(f"torch {torch.__version__}, built with CUDA {torch.version.cuda}, cuDNN "
                 f"{torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else 'n/a'}")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            prop = torch.cuda.get_device_properties(i)
            free, total = torch.cuda.mem_get_info(i)
            lines.append(f"cuda:{i} {prop.name}, {total / 2**30:.1f} GB total, {free / 2**30:.1f} GB free, "
                         f"compute capability {prop.major}.{prop.minor}, bf16 {torch.cuda.is_bf16_supported()}")
    else:
        lines.append("torch.cuda.is_available() is False: this is a CPU-only build or the driver is not visible.")
    return "\n".join(lines)


def _safetensors_params(path: Path) -> dict[str, int]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    counts: dict[str, int] = collections.Counter()
    for name, info in header.items():
        if name == "__metadata__":
            continue
        size = 1
        for d in info["shape"]:
            size *= d
        counts[info["dtype"]] += size
    return dict(counts)


@agent_tool(category="local", provider="safetensors header | torch", tags=["model", "parameters", "checkpoint",
            "count", "size", "weights"], requires_network=False)
def count_model_parameters(checkpoint_path: str) -> str:
    """Counts the parameters in a local checkpoint (.safetensors without PyTorch; .pt/.pth/.ckpt/.bin with PyTorch,
    loaded with weights_only=True so no code in the file runs) and lists the largest layers.

    Args:
        checkpoint_path: Path of the checkpoint inside the allowed folders.
    """
    file = safe_path(checkpoint_path)
    if not file.is_file():
        raise ToolError(f"{file} does not exist.")
    if file.suffix == ".safetensors":
        counts = _safetensors_params(file)
        total = sum(counts.values())
        return f"{file.name}: {total:,} parameters ({total / 1e6:.2f} M); by dtype {counts}"
    if importlib.util.find_spec("torch") is None:
        raise MissingDependencyError("Counting .pt/.pth/.ckpt files needs PyTorch.")
    import torch

    state = torch.load(file, map_location="cpu", weights_only=True)
    for key in ("state_dict", "model", "network_weights", "model_state_dict"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break
    tensors = {k: v for k, v in state.items() if hasattr(v, "numel")}
    total = sum(v.numel() for v in tensors.values())
    top = sorted(tensors.items(), key=lambda kv: -kv[1].numel())[:8]
    lines = [f"{file.name}: {total:,} parameters ({total / 1e6:.2f} M) in {len(tensors)} tensors", "Largest:"]
    lines += [f"- {k}: {tuple(v.shape)} = {v.numel():,}" for k, v in top]
    return "\n".join(lines)


@agent_tool(category="local", provider="pillow", tags=["dataset", "images", "structure", "classes", "statistics",
            "vision", "segmentation"], dependencies=["PIL"], requires_network=False)
def inspect_image_dataset(path: str, sample_size: int = 200) -> str:
    """Inspects an image dataset folder: splits (train/val/test), classes (sub-folders), files per class and split,
    file types, and image size/mode statistics from a sample. Recognizes images/masks folder pairs and medical
    formats (.nii.gz, .dcm, .mha).

    Args:
        path: Dataset root folder inside the allowed folders.
        sample_size: How many images to open for size/mode statistics, 10 to 2000.
    """
    from PIL import Image

    root = safe_path(path)
    if not root.is_dir():
        raise ToolError(f"{root} is not a folder.")
    files = [p for p in root.rglob("*") if p.is_file()]
    images = [p for p in files if p.suffix.lower() in IMAGE_SUFFIXES]
    medical = [p for p in files if p.suffix.lower() in MEDICAL_SUFFIXES]
    by_dir = collections.Counter(str(p.parent.relative_to(root)) for p in images + medical)
    suffixes = collections.Counter(p.suffix.lower() for p in files)
    lines = [f"{root}: {len(files)} files, {len(images)} images, {len(medical)} medical/array files",
             f"File types: {dict(suffixes.most_common(10))}", "Files per folder:"]
    lines += [f"- {d or '.'}: {n}" for d, n in sorted(by_dir.items())[:40]]
    names = {p.name.lower() for p in root.iterdir() if p.is_dir()}
    if names & {"train", "val", "valid", "test"}:
        lines.append(f"Splits found: {sorted(names & {'train', 'val', 'valid', 'test'})}")
    if names & {"images", "imagestr", "img"} and names & {"masks", "labels", "labelstr", "gt"}:
        lines.append("Looks like a segmentation dataset (image and mask/label folders).")
    sizes, modes = collections.Counter(), collections.Counter()
    step = max(1, len(images) // clamp(sample_size, 10, 2000))
    for p in images[::step][:clamp(sample_size, 10, 2000)]:
        try:
            with Image.open(p) as im:
                sizes[im.size] += 1
                modes[im.mode] += 1
        except Exception:
            sizes["unreadable"] += 1
    if sizes:
        lines.append(f"Sampled sizes (w,h): {dict(sizes.most_common(6))}; modes: {dict(modes)}")
    return cut("\n".join(lines), 8000)


@agent_tool(category="local", provider="pillow", tags=["dataset", "validate", "corrupt", "duplicates", "images",
            "quality"], dependencies=["PIL"], requires_network=False)
def validate_image_dataset(path: str, min_size: int = 32, check_duplicates: bool = True) -> str:
    """Checks an image dataset for problems: unreadable/corrupt files, very small images, exact duplicates (same
    bytes, also across splits = data leakage), empty files, and image/mask pairs with missing partners.

    Args:
        path: Dataset root folder inside the allowed folders.
        min_size: Images smaller than this (width or height) are reported.
        check_duplicates: Hash files to find exact duplicates.
    """
    from PIL import Image

    root = safe_path(path)
    images = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES]
    corrupt, small, empty = [], [], []
    hashes = collections.defaultdict(list)
    for p in images:
        if p.stat().st_size == 0:
            empty.append(p)
            continue
        try:
            with Image.open(p) as im:
                im.verify()
            with Image.open(p) as im:
                if min(im.size) < min_size:
                    small.append(f"{p.relative_to(root)} {im.size}")
        except Exception as e:
            corrupt.append(f"{p.relative_to(root)} ({type(e).__name__})")
        if check_duplicates:
            hashes[hashlib.md5(p.read_bytes()).hexdigest()].append(p.relative_to(root))
    dupes = [v for v in hashes.values() if len(v) > 1]
    cross = [v for v in dupes if len({x.parts[0] for x in v}) > 1]
    lines = [f"Checked {len(images)} images in {root}",
             f"- corrupt/unreadable: {len(corrupt)} {corrupt[:10]}",
             f"- empty files: {len(empty)}", f"- smaller than {min_size}px: {len(small)} {small[:10]}",
             f"- duplicate groups: {len(dupes)}; across top-level folders (possible leakage): {len(cross)} "
             f"{[list(map(str, v)) for v in cross[:5]]}"]
    img_dir = next((d for d in root.rglob("*") if d.is_dir() and d.name.lower() in ("images", "img")), None)
    mask_dir = next((d for d in root.rglob("*") if d.is_dir() and d.name.lower() in ("masks", "labels", "gt")), None)
    if img_dir and mask_dir:
        a = {p.stem for p in img_dir.iterdir() if p.is_file()}
        b = {p.stem for p in mask_dir.iterdir() if p.is_file()}
        lines.append(f"- images without mask: {len(a - b)} {sorted(a - b)[:10]}; masks without image: "
                     f"{len(b - a)} {sorted(b - a)[:10]}")
    return "\n".join(lines)


@agent_tool(category="local", provider="pandas", tags=["training", "log", "loss", "metrics", "curve", "epoch",
            "overfitting", "experiment"], dependencies=["pandas"], requires_network=False)
def analyze_training_log(path: str, metric: str = "", mode: str = "max") -> str:
    """Analyzes a training log (CSV/TSV, JSON lines, or text lines like 'epoch 3 loss=0.41 val_dice: 0.82'): finds
    the metrics, best epoch for a metric, last values, trend over the final 10% of epochs, and signs of overfitting
    (validation loss rising while training loss falls).

    Args:
        path: Log file inside the allowed folders.
        metric: Metric to optimize, e.g. 'val_dice' (empty = auto-detect a validation metric).
        mode: 'max' if higher is better (Dice, accuracy), 'min' if lower is better (loss).
    """
    import pandas as pd

    file = safe_path(path)
    text = file.read_text(encoding="utf-8", errors="ignore")
    df = None
    if file.suffix.lower() in (".csv", ".tsv"):
        df = pd.read_csv(file, sep=None, engine="python")
    elif text.lstrip().startswith("{"):
        df = pd.DataFrame([json.loads(l) for l in text.splitlines() if l.strip().startswith("{")])
    else:
        rows = []
        for line in text.splitlines():
            pairs = re.findall(r"([A-Za-z_][\w./]*)\s*[:=]\s*(-?\d+(?:\.\d+)?(?:e-?\d+)?)", line)
            if len(pairs) >= 2:
                rows.append({k: float(v) for k, v in pairs})
        df = pd.DataFrame(rows)
    df = df.select_dtypes("number")
    if df.empty:
        raise ToolError("No numeric metrics found in the log.")
    step_col = next((c for c in df.columns if c.lower() in ("epoch", "step", "iter", "iteration")), None)
    metrics = [c for c in df.columns if c != step_col]
    target = metric or next((c for c in metrics if c.lower().startswith("val") and "loss" not in c.lower()), metrics[0])
    if target not in df.columns:
        raise ToolError(f"Metric '{target}' not in {metrics}")
    best_idx = df[target].idxmax() if mode == "max" else df[target].idxmin()
    best_at = df.loc[best_idx, step_col] if step_col else best_idx
    tail = df.tail(max(3, len(df) // 10))
    lines = [f"{file.name}: {len(df)} records; metrics {metrics}" + (f"; step column '{step_col}'" if step_col else ""),
             f"Best {target} ({mode}) = {df[target].loc[best_idx]:.5g} at {step_col or 'row'} {best_at}",
             "Last values: " + ", ".join(f"{c}={df[c].iloc[-1]:.5g}" for c in metrics[:8]),
             "Trend over the last records: " + ", ".join(
                 f"{c} {'↑' if tail[c].iloc[-1] > tail[c].iloc[0] else '↓'}" for c in metrics[:8])]
    tr = next((c for c in metrics if "loss" in c.lower() and not c.lower().startswith("val")), None)
    vl = next((c for c in metrics if "loss" in c.lower() and c.lower().startswith("val")), None)
    if tr and vl:
        half = df.iloc[len(df) // 2:]
        if half[vl].iloc[-1] > half[vl].min() * 1.05 and half[tr].iloc[-1] < half[tr].iloc[0]:
            lines.append(f"Possible overfitting: {vl} rose {100 * (half[vl].iloc[-1] / half[vl].min() - 1):.1f}% above "
                         f"its minimum while {tr} kept falling.")
        else:
            lines.append("No clear overfitting signal in the second half of training.")
    return "\n".join(lines)


def _mask(path: str, threshold: int):
    import numpy as np
    from PIL import Image

    file = safe_path(path)
    with Image.open(file) as im:
        return np.asarray(im.convert("L")) > threshold


@agent_tool(category="local", provider="numpy", tags=["segmentation", "dice", "iou", "jaccard", "metrics", "mask",
            "evaluation"], dependencies=["numpy", "PIL"], requires_network=False)
def compute_segmentation_metrics(prediction_mask: str, ground_truth_mask: str, threshold: int = 127) -> str:
    """Computes binary segmentation metrics between a predicted and a ground-truth mask image: Dice, IoU (Jaccard),
    precision, recall, specificity, pixel accuracy and the foreground fractions.

    Args:
        prediction_mask: Predicted mask image path (non-zero/bright = foreground).
        ground_truth_mask: Ground-truth mask image path.
        threshold: Gray value above which a pixel counts as foreground (0-255).
    """
    p, g = _mask(prediction_mask, threshold), _mask(ground_truth_mask, threshold)
    if p.shape != g.shape:
        raise ToolError(f"Mask sizes differ: {p.shape} vs {g.shape}.")
    tp, fp = int((p & g).sum()), int((p & ~g).sum())
    fn, tn = int((~p & g).sum()), int((~p & ~g).sum())
    div = lambda a, b: a / b if b else float("nan")  # noqa: E731
    return (f"Dice {div(2 * tp, 2 * tp + fp + fn):.4f}, IoU {div(tp, tp + fp + fn):.4f}, precision {div(tp, tp + fp):.4f}, "
            f"recall {div(tp, tp + fn):.4f}, specificity {div(tn, tn + fp):.4f}, pixel accuracy "
            f"{div(tp + tn, p.size):.4f}; foreground: prediction {p.mean():.4f}, ground truth {g.mean():.4f} "
            f"(TP {tp}, FP {fp}, FN {fn}, TN {tn})")


@agent_tool(category="local", provider="numpy", tags=["classification", "accuracy", "f1", "precision", "recall",
            "confusion matrix", "metrics"], dependencies=["numpy"], requires_network=False)
def compute_classification_metrics(y_true: str, y_pred: str) -> str:
    """Computes classification metrics from two label lists: accuracy, per-class precision/recall/F1, macro-F1 and
    the confusion matrix.

    Args:
        y_true: Comma-separated true labels, e.g. 'cat,dog,dog,cat'.
        y_pred: Comma-separated predicted labels in the same order.
    """
    import numpy as np

    t = [x.strip() for x in y_true.split(",")]
    p = [x.strip() for x in y_pred.split(",")]
    if len(t) != len(p):
        raise ToolError(f"{len(t)} true labels but {len(p)} predictions.")
    labels = sorted(set(t) | set(p))
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for a, b in zip(t, p):
        cm[idx[a], idx[b]] += 1
    lines = [f"Accuracy {np.trace(cm) / cm.sum():.4f} on {cm.sum()} samples"]
    f1s = []
    for l, i in idx.items():
        tp = cm[i, i]
        prec = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        rec = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        lines.append(f"- {l}: precision {prec:.3f}, recall {rec:.3f}, F1 {f1:.3f}, support {cm[i, :].sum()}")
    lines.append(f"Macro F1 {np.mean(f1s):.4f}")
    lines.append("Confusion matrix (rows = true, columns = predicted) " + str(labels) + ":\n" + str(cm))
    return "\n".join(lines)


@agent_tool(category="local", provider="pandas", tags=["experiment", "compare", "results", "runs", "ablation",
            "table", "benchmark"], dependencies=["pandas"], requires_network=False)
def compare_experiments(paths: str, metric_columns: str = "", key_column: str = "") -> str:
    """Compares result files of several experiments (CSV/JSON): shows each run's final or best metrics side by side
    and ranks them.

    Args:
        paths: Comma-separated result files, or one folder (all CSV/JSON files inside are used).
        metric_columns: Comma-separated metrics to compare (empty = all numeric columns).
        key_column: Optional column identifying rows (e.g. 'dataset'); without it, the last row of each file is used.
    """
    import pandas as pd

    from tools.local.data_analysis import load_table

    items = [p.strip() for p in paths.split(",") if p.strip()]
    files = []
    for item in items:
        f = safe_path(item)
        files += sorted(list(f.glob("*.csv")) + list(f.glob("*.json"))) if f.is_dir() else [f]
    if not files:
        raise ToolError("No result files found.")
    rows = []
    for f in files:
        df = load_table(str(f))
        cols = [c.strip() for c in metric_columns.split(",") if c.strip()] or list(df.select_dtypes("number").columns)
        if key_column and key_column in df.columns:
            for _, r in df.iterrows():
                rows.append({"run": f.stem, key_column: r[key_column], **{c: r.get(c) for c in cols}})
        else:
            rows.append({"run": f.stem, **{c: df[c].iloc[-1] for c in cols if c in df.columns}})
    table = pd.DataFrame(rows)
    first_metric = next((c for c in table.columns if c not in ("run", key_column)), None)
    if first_metric:
        table = table.sort_values(first_metric, ascending=False)
    return cut(f"Compared {len(files)} runs (sorted by {first_metric}):\n{table.round(4).to_string(index=False)}", 10000)
