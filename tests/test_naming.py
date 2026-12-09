from pathlib import Path

import pytest
import yaml
from kitsune import naming

CASES = [
    ("train_pilot", "sft", "Kitsune-Tales-JP-sft-pilot", ["jp", "sft", "pilot"]),
    ("train_main", "sft", "Kitsune-Tales-JP-sft", ["jp", "sft"]),
    ("train_en_main", "sft", "Kitsune-Tales-EN-sft", ["en", "sft"]),
    ("ablation_r16", "sft", "Kitsune-Tales-JP-sft-r16-d25", ["jp", "sft", "ablation"]),
    ("ablation_r64", "sft", "Kitsune-Tales-JP-sft-r64-d25", ["jp", "sft", "ablation"]),
    ("ablation_data10", "sft", "Kitsune-Tales-JP-sft-d10", ["jp", "sft", "ablation"]),
    ("ablation_data30", "sft", "Kitsune-Tales-JP-sft-d30", ["jp", "sft", "ablation"]),
    ("train_dpo", "dpo", "Kitsune-Tales-JP-dpo", ["jp", "dpo"]),
    ("train_dpo_en", "dpo", "Kitsune-Tales-EN-dpo", ["en", "dpo"]),
]


@pytest.mark.parametrize(("config", "stage", "name", "tags"), CASES)
def test_run_names_and_tags(config, stage, name, tags, monkeypatch):
    monkeypatch.setattr(naming, "gpu_tag", lambda: None)
    cfg = yaml.safe_load(Path(f"configs/{config}.yaml").read_text(encoding="utf-8"))
    assert naming.run_name(stage, cfg) == name
    assert naming.run_tags(stage, cfg) == tags


def test_gpu_tag_is_appended(monkeypatch):
    monkeypatch.setattr(naming, "gpu_tag", lambda: "H100")
    assert naming.run_tags("sft", {"lang": "en"}) == ["en", "sft", "H100"]


def test_seed_suffix():
    assert naming.run_name("dpo", {"lang": "en", "seed": 7}) == "Kitsune-Tales-EN-dpo-s7"


def test_run_summary_keeps_only_the_headline_numbers():
    summary = {
        "run_name": "sft-main",
        "eval_ppl": 3.1,
        "job_hours": 0.5,
        "job_usd": 2.4,
        "train_loss": 1.2,
        "peak_gpu_mem_gib": 41.0,
        "tokens_per_s_mean": None,
        "data": {"train": {}},
    }
    assert naming.run_summary(summary) == {
        "eval_ppl": 3.1,
        "job_hours": 0.5,
        "job_usd": 2.4,
        "peak_gpu_mem_gib": 41.0,
    }


def test_drop_trainer_summary():
    summary = {"train_runtime": 10.0, "total_flos": 1e15, "train/loss": 1.1, "job_usd": 2.4}
    naming.drop_trainer_summary(summary)
    assert summary == {"train/loss": 1.1, "job_usd": 2.4}
