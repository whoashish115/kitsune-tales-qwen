"""Short W&B run names and tags.

jp-sft, en-sft, jp-dpo, en-dpo for the main runs; a setting that differs from the main run is added at the end
(jp-sft-r16, jp-sft-d10). The full settings are in each run's config.
"""

from __future__ import annotations

from typing import Any

from kitsune import versions


def run_name(stage: str, cfg: dict[str, Any]) -> str:
    """Language and stage, plus the LoRA rank, data share or seed when they differ from the main run."""
    parts = [versions.LANG_SUFFIX[cfg.get("lang", "ja")].lower(), stage]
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
    """Two tags: language and stage."""
    return [versions.LANG_SUFFIX[cfg.get("lang", "ja")].lower(), stage]
