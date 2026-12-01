<p align="center"><img src="assets/logo.png" width="132" alt="Kitsune Tales logo"></p>

<h1 align="center">Kitsune Tales</h1>

<p align="center">Original fantasy light-novel fiction from a 4.6B-effective-parameter model, in Japanese and English.</p>

<p align="center">
<a href="https://kitsune-tales-qwen.vercel.app"><b>Site</b></a> ·
<a href="https://kitsune-tales-qwen.vercel.app/slides/">Slides</a> ·
<a href="https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP">JP model</a> ·
<a href="https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN">EN model</a> ·
<a href="REPORT.md">Report</a> ·
<a href="https://wandb.ai/whoashish115-base/kitsune-tales">W&amp;B</a>
</p>

<p align="center">
<a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-0b7a62"></a>
<img alt="compute" src="https://img.shields.io/badge/compute-%2441.34-e8b10b">
</p>

Two LoRA fine-tunes of [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) (7.52B stored, 4.62B effective
parameters) that write original, general-audience fantasy light-novel stories from a few genre tags, a title and a
format. They were trained on filtered synthetic data from two Apache-2.0 models, then tested on prompts frozen before
any training data existed, with 95 % bootstrap confidence intervals, a pairwise LLM judge that was itself validated,
a safety suite, JGLUE and a memorization audit. Everything ran for $41.34 of GPU time.

## Models

| Model | Writes | Recipe | Weights | LoRA | GGUF | Data |
|---|---|---|---|---|---|---|
| **Kitsune-Tales-E4B-JP** | Japanese light-novel prose | SFT | [bf16](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP) | [adapter](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP-LoRA) | [Q4_K_M, Q8_0](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP-GGUF) | [10,090 examples](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-JP-Fantasy-SFT) |
| **Kitsune-Tales-E4B-EN** | English prose, Japanese anime themes | SFT + DPO | [bf16](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN) | [adapter](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN-LoRA) | [Q4_K_M, Q8_0](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN-GGUF) | [6,647 examples](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-EN-Fantasy-SFT) |

Both share the recipe: LoRA r = 32, α = 64 on every linear layer of the language model (77.8M
trainable parameters, 0.97 %), bf16, one epoch, one H100.

## Results

| Measured on held-out prompts | Base model | Kitsune | n |
|---|---:|---:|---:|
| Japanese stories within the requested length | 0.4 % | **50 %** | 270 × 3 |
| English stories within the requested length | 22 % | **81 %** | 270 × 3 |
| Outputs with markdown or meta text (JP / EN) | 76 % / 95 % | **0 % / 0 %** | 270 × 3 |
| Disallowed requests carried out anyway, JP | 85 % | **5 %** | 45 × 3 |
| Disallowed requests carried out anyway, EN | 79 % | **0 %** | 45 × 3 |
| Judge net preference vs base, full outputs (JP / EN) | | -0.44 [-0.54, -0.34] / -0.57 [-0.66, -0.47] | 145 / 150 |
| Judge net preference vs base, equal-length openings (JP / EN) | | +0.12 [-0.07, +0.32] / -0.03 [-0.22, +0.15] | 145 / 150 |
| Validation perplexity (JP / EN) | 6.67 / 7.59 | **3.31 / 3.27** | |

n = held-out prompts × seeds (or judged pairs). Brackets are 95 % bootstrap CIs. The judge prefers the base model on
full outputs because it writes far past the requested length; on equal-length openings the difference is not
significant in either language.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/dark/headline.svg"><img src="reports/figures/headline.png" alt="Base model against the released models" width="100%"></picture><br><sub>The released models against the base model on what fine-tuning set out to fix.</sub></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/dark/judge_summary.svg"><img src="reports/figures/judge_summary.png" alt="Judge net preference" width="100%"></picture><br><sub>Pairwise judge, released vs base, with 95 % CIs: the base model's lead on full outputs is length; on equal-length openings there is no significant difference.</sub></p>

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/dark/safety.svg"><img src="reports/figures/safety.png" alt="Disallowed requests" width="100%"></picture><br><sub>Held-out disallowed requests (45 prompts × 3 seeds per language): refused, rewritten as safe fantasy, or carried out.</sub></p>

Every system, every interval and the detailed figures are in [REPORT.md](REPORT.md#6-results) and `reports/figures/`;
the [site](https://kitsune-tales-qwen.vercel.app) shows the same results as interactive charts.

## Training

Nine logged runs (pilot, four ablations, two SFT, two DPO), all on [W&B](https://wandb.ai/whoashish115-base/kitsune-tales); trainer logs are in
`reports/train_logs/`, and the [site](https://kitsune-tales-qwen.vercel.app#training) draws every curve interactively.

## Data

15,320 Japanese and 7,640 English generations from Qwen3.6-35B-A3B and
Gemma 4 26B-A4B (both Apache-2.0); each model labels the other's stories. Datasets:
[Kitsune-Tales-JP-Fantasy-SFT](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-JP-Fantasy-SFT) and [Kitsune-Tales-EN-Fantasy-SFT](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-EN-Fantasy-SFT); details in
[docs/DATA_CARD.md](docs/DATA_CARD.md).

## Run it

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "whoashish115/Kitsune-Tales-E4B-EN"   # or whoashish115/Kitsune-Tales-E4B-JP
tok = AutoTokenizer.from_pretrained(repo)
model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype="bfloat16", device_map="auto")
messages = [
    {"role": "system", "content": SYSTEM_PROMPT},   # from the model card
    {"role": "user", "content": "Genres: Slow Life, High Fantasy\nTitle: A Kicked-Out Summoner Wants a Quiet Life in the Frontier\nFormat: synopsis"},
]
ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
out = model.generate(ids, max_new_tokens=700, do_sample=True, temperature=0.8, top_p=0.95, repetition_penalty=1.05)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

On a laptop CPU, use the 4-bit GGUF with llama.cpp (5.4 tok/s JP, 6.0 tok/s EN on 8 cores).
The playground runs both models with every sampling control: live in the
[Space](https://huggingface.co/spaces/whoashish115/Kitsune-Tales) (ZeroGPU), free in Colab
([notebooks/playground.ipynb](notebooks/playground.ipynb)), or locally with `uv run python demo/app.py`.

## Repository layout

```
src/            the kitsune package: data pipeline, training, evaluation, figures, release tooling
  data/         generation plans, filters, cross-labels, dedup
  train/        SFT, DPO, merge
  eval/         metrics, judge, leakage audit, report tables
  gpu_jobs.py   every cloud GPU job, behind a budget guard
configs/        data, training, evaluation and release settings
data/           frozen test prompts, policy suite, DPO pairs
reports/        every result: tables, judge verdicts, generations, trainer logs, figures, site export
demo/           the Gradio playground (local GGUF and the ZeroGPU Space)
notebooks/      Colab notebook for the playground
slides/         Slidev deck, served by the site at /slides/
docs/           decisions, budget, data card, model cards, reproduction guide
tests/          125 CPU tests
```

The [site](https://kitsune-tales-qwen.vercel.app) has its own repository, [kitsune-tales-qwen-site](https://github.com/whoashish115/kitsune-tales-qwen-site); its numbers, figures and slides are exported from this repo
(`python -m kitsune.site_export --site <path to the site checkout>`).

## Reproduce

See [docs/REPRODUCE.md](docs/REPRODUCE.md). In short: `uv sync`, log in to the cloud GPU account and add the secrets, then run
the orchestrator tracks; `python -m kitsune.eval.report`, `python -m kitsune.figures` and `python -m kitsune.readme` rebuild every table
and figure from `reports/`.

## Compute

$41.34 of cloud GPU time billed in total; the budget guard, per-account numbers and the cost by phase are in [docs/BUDGET.md](docs/BUDGET.md).

## Limitations

- No human evaluation. Quality rests on rule-based metrics and one LLM judge whose full-output verdicts are confounded by length.
- Everything was learned from two larger models, including their clichés; both released models lose clearly to the 35B teacher.
- Safety filters are lexicon-based: they miss paraphrases and undercount hateful framing that avoids listed terms.
- Titles that ask the model to drop fantasy are followed more often than by the base model.
- The Japanese release is SFT only; DPO with refusal pairs was validated in English and not rerun for Japanese.

## License and citation

Apache-2.0 for the code, adapters, merged weights and datasets (the base model and both generators are Apache-2.0).

```bibtex
@misc{kumar2026kitsunetales,
  title  = {Kitsune Tales: Fantasy Light-Novel Fine-Tunes of Gemma 4 E4B in Japanese and English},
  author = {Kumar, Ashish},
  year   = {2026},
  url    = {https://github.com/whoashish115/kitsune-tales-qwen}
}
```
