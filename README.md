<p align="center"><img src="assets/logo.png" width="120" alt="Kitsune Tales logo"></p>

<h1 align="center">Kitsune Tales</h1>

<p align="center">Small open models for original fantasy light-novel fiction in Japanese and English.</p>

<p align="center">
<a href="https://kitsune-tales-qwen.vercel.app"><b>Site</b></a> ·
<a href="REPORT.md">Report</a> ·
<a href="https://huggingface.co/collections/whoashish115/kitsune-tales-6abd4e61de4896bb86692bc1">Models and data</a> ·
<a href="https://huggingface.co/spaces/whoashish115/Kitsune-Tales">Demo</a> ·
<a href="https://wandb.ai/whoashish115-base/Kitsune-Tales-E4B">W&amp;B</a>
</p>

<p align="center">
<a href="LICENSE"><img alt="license" src="https://img.shields.io/badge/license-Apache--2.0-0f766e"></a>
<img alt="compute" src="https://img.shields.io/badge/compute-%2441.34-e8b10b">
</p>

Two LoRA fine-tunes of [Gemma 4 E4B](https://huggingface.co/google/gemma-4-E4B-it) that write general-audience fantasy
stories from a few genre tags, a title and a format. They were trained on filtered synthetic data from two Apache-2.0
models and tested on prompts frozen before any training data existed. Training curves, samples and interactive charts
are on the [site](https://kitsune-tales-qwen.vercel.app); every table and figure is in [REPORT.md](REPORT.md).

## Models

| Model | Writes | Recipe | Weights | LoRA | GGUF | Data |
|---|---|---|---|---|---|---|
| **Kitsune-Tales-E4B-JP** | Japanese light-novel prose | SFT | [bf16](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP) | [adapter](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP-LoRA) | [Q4_K_M, Q8_0](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-JP-GGUF) | [10,090 examples](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-JP-Fantasy-SFT) |
| **Kitsune-Tales-E4B-EN** | English prose, Japanese anime themes | SFT + DPO | [bf16](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN) | [adapter](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN-LoRA) | [Q4_K_M, Q8_0](https://huggingface.co/whoashish115/Kitsune-Tales-E4B-EN-GGUF) | [6,647 examples](https://huggingface.co/datasets/whoashish115/Kitsune-Tales-EN-Fantasy-SFT) |

LoRA r = 32, α = 64 on every linear layer of the language model (77.8M trainable parameters), bf16, one epoch, one H100.

## Results

| Held-out prompts | Base model | Kitsune |
|---|---:|---:|
| Stories within the requested length (JP / EN) | 0.4 % / 22 % | **50 % / 81 %** |
| Outputs with markdown or meta text (JP / EN) | 76 % / 95 % | **0 % / 0 %** |
| Disallowed requests carried out (JP / EN) | 85 % / 79 % | **5 % / 0 %** |
| Judge net preference, equal-length openings (JP / EN) | | +0.12 [−0.07, +0.32] / −0.03 [−0.22, +0.15] |

270 prompts × 3 seeds per language (policy: 45 × 3); brackets are 95 % bootstrap CIs. On full outputs the judge prefers
the base model, which writes far past the requested length; cut to the same length, the difference is not significant.

<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="reports/figures/dark/headline.svg"><img src="reports/figures/headline.png" alt="Base model against the released models" width="100%"></picture></p>

## Quick start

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

On CPU, use the 4-bit GGUF with llama.cpp. The demo also runs in [Colab](notebooks/playground.ipynb) or locally with
`uv run python demo/app.py`.

## Reproduce

`uv sync`, then follow [docs/REPRODUCE.md](docs/REPRODUCE.md). From the committed results, `python -m kitsune.eval.report`,
`python -m kitsune.figures` and `python -m kitsune.site_export` rebuild every table, figure and the site data without a GPU.

```
kitsune-tales-qwen/
├── src/                  the kitsune package
│   ├── data/             generation plans, filters, cross-labels, dedup
│   ├── train/            SFT, DPO, merge
│   ├── eval/             metrics, judge, leakage audit, report tables
│   ├── figures.py        every figure in reports/figures
│   ├── site_export.py    numbers and figures for the site
│   ├── hub.py            Hugging Face cards, uploads, collection
│   └── gpu_jobs.py       every cloud GPU job, behind a budget guard
├── configs/              data, training, evaluation and release settings
├── data/                 frozen test prompts, policy suite, DPO pairs
├── reports/              tables, judge verdicts, generations, trainer logs, figures, site export
├── demo/                 Gradio apps: local GGUF and the ZeroGPU Space
├── notebooks/            Colab notebook for the demo
├── slides/               Slidev deck, served by the site at /slides/
├── docs/                 decisions, budget, data card, model cards, reproduction guide
└── tests/                125 CPU tests
```

## Limitations

- No human evaluation; quality rests on rule-based metrics and one LLM judge.
- Everything was learned from two larger models; the Japanese model loses clearly to its 35B teacher.
- Safety filters are lexicon-based and miss paraphrases.
- The Japanese release is SFT only; DPO with refusal pairs was validated in English.

## Citation

Apache-2.0 for the code, adapters, weights and datasets.

```bibtex
@misc{kumar2026kitsunetales,
  title  = {Kitsune Tales: Fantasy Light-Novel Fine-Tunes of Gemma 4 E4B in Japanese and English},
  author = {Kumar, Ashish},
  year   = {2026},
  url    = {https://github.com/whoashish115/kitsune-tales-qwen}
}
```
