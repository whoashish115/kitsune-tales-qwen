"""W&B run names and tags.

Names are ``{family}-{language}-{stage}`` plus the settings that differ from the main run, as in
Kitsune-Tales-JP-sft, Kitsune-Tales-EN-dpo, Kitsune-Tales-JP-sft-r16-d25 (LoRA rank 16, 25 % of the data) and
Kitsune-Tales-JP-sft-pilot. Tags: language, stage, run type (pilot, ablation) and GPU. Every setting is in the
run's config.
"""

from __future__ import annotations

import re
from typing import Any

from kitsune import versions


def _lang(cfg: dict[str, Any]) -> str:
    return versions.LANG_SUFFIX[cfg.get("lang", "ja")]


def run_name(stage: str, cfg: dict[str, Any]) -> str:
    parts = [versions.MODEL_FAMILY, _lang(cfg).upper(), stage]
    if cfg.get("wandb_tag") == "pilot":
        return "-".join([*parts, "pilot"])
    if stage != "dpo":
        if cfg.get("lora_r", 32) != 32:
            parts.append(f"r{cfg['lora_r']}")
        frac = cfg.get("data_fraction", 1.0)
        if frac < 1.0:
            parts.append(f"d{round(frac * 100)}")
    if cfg.get("seed", 42) != 42:
        parts.append(f"s{cfg['seed']}")
    return "-".join(parts)


def run_tags(stage: str, cfg: dict[str, Any]) -> list[str]:
    tags = [_lang(cfg), stage]
    if cfg.get("wandb_tag"):
        tags.append(cfg["wandb_tag"])
    gpu = gpu_tag()
    if gpu:
        tags.append(gpu)
    return tags


def gpu_tag() -> str | None:
    """Short name of the first CUDA device (NVIDIA H100 80GB HBM3 -> H100), or None without a GPU."""
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    m = re.search(r"\b([A-Z]\d{1,3}[A-Z]?)\b", torch.cuda.get_device_name(0))
    return m.group(1) if m else None
