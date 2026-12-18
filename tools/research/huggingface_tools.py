"""Hugging Face Hub: model, dataset and Space search, and model memory estimates (keyless for public repos;
HF_TOKEN raises rate limits and allows gated repos). Uses huggingface_hub, which smolagents already depends on.
Nothing is downloaded: parameter counts come from safetensors headers via the Hub API."""

from __future__ import annotations

import os

from core.exceptions import EmptyResultError, ToolError
from core.observation import ToolResult, cite
from core.tool_registry import agent_tool
from tools._util import clamp

BYTES = {"F64": 8, "F32": 4, "BF16": 2, "F16": 2, "F8_E4M3": 1, "F8_E5M2": 1, "I64": 8, "I32": 4, "I16": 2,
         "I8": 1, "U8": 1, "BOOL": 1}


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ.get("HF_TOKEN") or None)


def _list(kind: str, query: str, n: int, sort: str, extra: dict) -> list:
    api = _api()
    fn = {"model": api.list_models, "dataset": api.list_datasets, "space": api.list_spaces}[kind]
    try:
        return list(fn(search=query or None, sort=sort, limit=n, **extra))
    except Exception as e:
        raise ToolError(f"Hugging Face Hub search failed ({type(e).__name__}: {str(e)[:150]})") from e


@agent_tool(category="research", provider="huggingface hub", tags=["models", "huggingface", "pretrained", "vision",
            "checkpoint"], dependencies=["huggingface_hub"], optional_key_env=["HF_TOKEN"],
            reference="public-apis: Hugging Face")
def search_huggingface_models(query: str = "", task: str = "", max_results: int = 10, sort: str = "downloads",
                              library: str = "") -> str:
    """Searches models on the Hugging Face Hub and returns id, task, library, downloads, likes and last update.

    Args:
        query: Words in the model id, e.g. 'segformer' or 'medsam'.
        task: Optional pipeline tag, e.g. 'image-segmentation', 'image-classification', 'object-detection',
            'depth-estimation', 'text-generation'.
        max_results: Number of models, 1 to 50.
        sort: 'downloads', 'likes', 'trending_score' or 'last_modified'.
        library: Optional library filter, e.g. 'transformers', 'timm', 'pytorch'.
    """
    extra = {}
    if task:
        extra["pipeline_tag"] = task
    if library:
        extra["filter"] = library.strip().lower()  # huggingface_hub 2.x: libraries are filter tags
    models = _list("model", query, clamp(max_results, 1, 50), sort, extra)
    if not models:
        raise EmptyResultError(f"No Hub models match query='{query}' task='{task}'.")
    lines = [f"Hugging Face models (query='{query}', task='{task or 'any'}', sorted by {sort}):"]
    for m in models:
        url = f"https://huggingface.co/{m.id}"
        sid = cite(url, m.id, "repo", "huggingface", str(getattr(m, "last_modified", "") or "")[:10] or None,
                   "search_huggingface_models")
        lines.append(f"[{sid}] {m.id} — {getattr(m, 'pipeline_tag', None) or '?'}, "
                     f"{getattr(m, 'library_name', None) or '?'}, downloads {getattr(m, 'downloads', '?')}, "
                     f"likes {getattr(m, 'likes', '?')}\n    {url}")
    lines.append("Use estimate_model_memory(model_id) to check whether a model fits your GPU.")
    return ToolResult("\n".join(lines), data=[m.id for m in models])


@agent_tool(category="research", provider="huggingface hub", tags=["datasets", "huggingface", "benchmark", "data"],
            dependencies=["huggingface_hub"], optional_key_env=["HF_TOKEN"])
def search_huggingface_datasets(query: str, max_results: int = 10, sort: str = "downloads") -> str:
    """Searches datasets on the Hugging Face Hub and returns id, downloads, likes, tags and URL.

    Args:
        query: Words in the dataset id, e.g. 'brain tumor segmentation' or 'cityscapes'.
        max_results: Number of datasets, 1 to 50.
        sort: 'downloads', 'likes', 'trending_score' or 'last_modified'.
    """
    sets = _list("dataset", query, clamp(max_results, 1, 50), sort, {})
    if not sets:
        raise EmptyResultError(f"No Hub datasets match '{query}'.")
    lines = [f"Hugging Face datasets for '{query}':"]
    for d in sets:
        url = f"https://huggingface.co/datasets/{d.id}"
        sid = cite(url, d.id, "repo", "huggingface", None, "search_huggingface_datasets")
        tags = [t for t in (getattr(d, "tags", None) or []) if t.startswith(("task_categories:", "modality:",
                                                                               "size_categories:", "license:"))]
        lines.append(f"[{sid}] {d.id} — downloads {getattr(d, 'downloads', '?')}, likes {getattr(d, 'likes', '?')}"
                     f"\n    {url}\n    {', '.join(tags[:6])}")
    return ToolResult("\n".join(lines), data=[d.id for d in sets])


@agent_tool(category="research", provider="huggingface hub", tags=["spaces", "huggingface", "demo", "app"],
            dependencies=["huggingface_hub"], optional_key_env=["HF_TOKEN"])
def search_huggingface_spaces(query: str, max_results: int = 10) -> str:
    """Searches Hugging Face Spaces (demo apps) and returns id, SDK, likes and URL.

    Args:
        query: Words in the Space id, e.g. 'segment anything' or 'agents course'.
        max_results: Number of Spaces, 1 to 50.
    """
    spaces = _list("space", query, clamp(max_results, 1, 50), "likes", {})
    if not spaces:
        raise EmptyResultError(f"No Spaces match '{query}'.")
    lines = [f"Hugging Face Spaces for '{query}':"]
    for s in spaces:
        url = f"https://huggingface.co/spaces/{s.id}"
        sid = cite(url, s.id, "repo", "huggingface", None, "search_huggingface_spaces")
        lines.append(f"[{sid}] {s.id} — sdk {getattr(s, 'sdk', '?')}, likes {getattr(s, 'likes', '?')}\n    {url}")
    return ToolResult("\n".join(lines), data=[s.id for s in spaces])


def count_parameters(model_id: str) -> tuple[int, dict]:
    """Parameter count and dtype breakdown from safetensors headers (no weights downloaded)."""
    try:
        meta = _api().get_safetensors_metadata(model_id)
        counts = dict(meta.parameter_count)
        return sum(counts.values()), counts
    except Exception as e:
        first_error = e
    # Older repos only have pytorch_model.bin: estimate from the file size, assuming fp32 (4 bytes per parameter).
    try:
        info = _api().model_info(model_id, files_metadata=True)
    except Exception as e:
        raise ToolError(f"Model '{model_id}' not found or not accessible ({type(e).__name__}; set HF_TOKEN for "
                        f"gated models).") from e
    weights = [s for s in info.siblings or [] if s.rfilename.endswith((".bin", ".pt", ".pth", ".ckpt"))
               and "optimizer" not in s.rfilename and s.size]
    if not weights:
        raise ToolError(f"'{model_id}' has neither safetensors metadata ({type(first_error).__name__}) nor "
                        f"PyTorch weight files to measure.")
    size = sum(s.size for s in weights)
    return size // 4, {"F32 (estimated from .bin file size)": size // 4}


@agent_tool(category="local", provider="huggingface hub", tags=["gpu", "vram", "memory", "model", "parameters",
            "fits", "16gb"], dependencies=["huggingface_hub"], requires_network=True, optional_key_env=["HF_TOKEN"])
def estimate_model_memory(model_id: str, gpu_memory_gb: float = 16.0, training: bool = False) -> str:
    """Counts a Hub model's parameters (from its safetensors headers, without downloading) and estimates the GPU
    memory needed for inference in fp16/bf16, int8 and 4-bit, and roughly for full fine-tuning with Adam.

    Args:
        model_id: Hub model id, e.g. 'nvidia/segformer-b5-finetuned-ade-640-640'.
        gpu_memory_gb: Your GPU memory in GB (16 for an RTX 4060 Ti 16 GB).
        training: Also estimate full fine-tuning memory (weights + gradients + Adam states, without activations).
    """
    total, by_dtype = count_parameters(model_id)
    weights_bytes = sum(n * BYTES.get(dtype.split()[0], 2) for dtype, n in by_dtype.items())
    gb = 1024 ** 3
    est = {"stored weights": weights_bytes / gb, "fp16/bf16 inference": total * 2 * 1.2 / gb,
           "int8 inference": total * 1 * 1.2 / gb, "4-bit inference": total * 0.55 * 1.2 / gb}
    if training:
        est["full fine-tuning fp32 Adam (no activations)"] = total * 16 / gb
        est["mixed precision Adam (no activations)"] = total * 18 / gb
    url = f"https://huggingface.co/{model_id}"
    sid = cite(url, model_id, "repo", "huggingface", None, "estimate_model_memory")
    lines = [f"[{sid}] {model_id}: {total / 1e6:,.1f} M parameters ({', '.join(f'{k}: {v / 1e6:,.1f}M' for k, v in by_dtype.items())})",
             "Estimates (rule of thumb: +20% overhead for inference; activations, batch size and image size add more):"]
    for name, value in est.items():
        fits = "fits" if value <= gpu_memory_gb * 0.9 else "does NOT fit"
        lines.append(f"- {name}: {value:.2f} GB -> {fits} in {gpu_memory_gb:g} GB")
    return ToolResult("\n".join(lines), data={"parameters": total, "by_dtype": by_dtype, "estimates_gb": est})
