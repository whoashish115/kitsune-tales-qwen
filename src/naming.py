"""W&B run names, tags and summary.

Names are ``{family}-{language}-{stage}`` plus the settings that differ from the main run, as in
Kitsune-Tales-JP-sft, Kitsune-Tales-EN-dpo, Kitsune-Tales-JP-sft-r16-d25 (LoRA rank 16, 25 % of the data) and
Kitsune-Tales-JP-sft-pilot. Tags: language, stage, run type (pilot, ablation) and GPU. Every setting is in the
run's config.

The run summary keeps only a few end-of-run numbers (SUMMARY_KEYS). Everything else is either logged at every
step or kept in the run's summary.json and the adapter artifact's metadata: a value logged once has no step, so
the workspace would draw it as an empty line chart.
"""

from __future__ import annotations

import re
from typing import Any

from kitsune import versions

# End-of-run numbers kept in the W&B run summary.
SUMMARY_KEYS = ("eval_ppl", "job_hours", "job_usd", "peak_gpu_mem_gib")
# Values the transformers W&B callback writes to the summary once training ends.
TRAINER_SUMMARY_KEYS = (
    "train_runtime",
    "train_samples_per_second",
    "train_steps_per_second",
    "train_loss",
    "total_flos",
)


def run_summary(summary: dict[str, Any]) -> dict[str, float]:
    """The SUMMARY_KEYS of a run's summary.json that have a number."""
    return {k: summary[k] for k in SUMMARY_KEYS if isinstance(summary.get(k), int | float)}


def drop_trainer_summary(summary: Any) -> None:
    """Remove the TRAINER_SUMMARY_KEYS from a W&B run summary (wandb.summary)."""
    present = set(summary.keys())
    for k in TRAINER_SUMMARY_KEYS:
        if k in present:
            del summary[k]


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
