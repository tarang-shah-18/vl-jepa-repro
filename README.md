# VL-JEPA@Scale-Down

A reproducible, small-scale study of **VL-JEPA** (arXiv:2512.10942, Meta FAIR) built to run on
free-tier Google Colab (T4, 16GB). Two deliverables:

1. **Demo** — inference with the official `delong-chen/VL-JEPA` checkpoints: image/video
   understanding, image<->text retrieval, open-vocabulary classification, and the signature
   *semantic streaming* (event-driven, low-latency description).
2. **Paper** — a scaled-down reproduction of the paper's central controlled comparison
   (latent-space text prediction vs. token-space generation at matched compute) plus a
   design-space analysis (masking ratio, EMA momentum, multi-token prediction,
   language-conditioned dropout, predictor depth). Target: arXiv preprint + ML workshop.

## Why small scale works

The full VL-JEPA (1.6B params, ~630M video/image-text pairs) is not trainable on free Colab.
However, VL-JEPA **freezes the V-JEPA 2 vision tower** and trains only the text tower +
predictor. We reproduce that setting faithfully:

- Vision tower: **frozen V-JEPA 2.1 `ViT-B/16` (80M)**, loaded from HF (MIT license).
- Trained modules: a small text encoder, a cross-modal predictor, and an EMA target encoder
  (~50-100M params).
- Baseline: the same frozen vision tower + a matched-parameter autoregressive token-space
  decoder (GPT-style), trained on the same data with the same compute budget.

## Repo layout

```
vl-jepa-repro/
├── configs/                 # YAML run configs (per experiment)
├── docs/method_notes.md     # Loss formulas + hyperparameters extracted from the paper
├── vljepa/
│   ├── data/                # HF-based image-text datasets + Drive shard cache + frozen V-JEPA 2.1 tower
│   ├── models/              # text encoder, predictor (mask-token), EMA target, LCD masking
│   ├── losses/              # JEPA-style text-embedding prediction losses
│   ├── eval/                # retrieval, classification, generation metrics
│   └── train.py             # resume-safe training loop
├── scripts/colab_setup.py   # one-shot Colab environment + Drive setup
├── scripts/build_shards.py  # HF dataset -> preprocessed .pt shard cache
├── notebooks/               # 01_demo, 02_eval, 03_ablation
├── app/                     # Gradio demo app
├── paper/                   # LaTeX source
└── third_party/vjepa2/      # vendored facebookresearch/vjepa2 (MIT) — reuse point
```

## Quickstart (Colab)

```python
!git clone https://github.com/<you>/vl-jepa-repro.git
%cd vl-jepa-repro
!python scripts/colab_setup.py --mount-drive
```

## Licensing

- VL-JEPA paper text is CC-BY-4.0; official **model weights are `fair-noncommercial-research`
  (gated)** — research use only.
- `facebookresearch/vjepa2` is MIT / Apache-2.0.
- This repo is a research/reproduction effort and is not affiliated with Meta FAIR.
