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

## Reproduce the paper results (one command)

Open **`notebooks/04_run_all.ipynb`** on a Colab T4. It runs the entire pipeline
through `scripts/run_all.py` — data sharding, VL-JEPA + baseline training,
evaluation, and design-space ablations — then fills the paper's result tables
via `scripts/update_paper_tables.py`. Resume-safe (survives disconnects; every
stage skips if already done).

Manual equivalent:

```bash
python scripts/run_all.py --dataset flickr30k \
    --base-dir /content/drive/MyDrive/vljepa \
    --steps 20000 --batch 16 \
    --train-images 15000 --test-images 2000 \
    --img-size 384 --max-len 64 --n-targets 8

# after the run, fill the paper tables:
python scripts/update_paper_tables.py --paper paper/main.tex
```

Prerequisites that **only you can complete** (see `DEVIATIONS.md`):

1. **T4 GPU + Google account** — the runs need a free Colab T4; this repo has
   no way to provision a GPU on your behalf.
2. **HF_TOKEN secret** — Flickr30k is gated. Accept the license on
   <https://huggingface.co/datasets/nlphuji/flickr30k> and add your read token
   as a Colab secret named `HF_TOKEN`.
3. **Gated VL-JEPA weights** (optional, demo only) — accept
   `fair-noncommercial-research` on <https://huggingface.co/delong-chen/VL-JEPA>
   with the same token.
4. **20k training steps (~2-3 h on T4)** — I verified the whole pipeline
   end-to-end on CPU (see `results/paper_results.md`, synthetic), but the real
   numbers only come from that GPU run.

The paper's `TBD` tables stay empty until step 4 runs; the fill script
deliberately refuses to substitute validation results.

## Local validation (no GPU, no HF auth)

```bash
python scripts/run_all.py --synthetic --steps 20 --ablations n_targets
```

Trains both models on synthetic 96px shards with a random tower and writes
`results/paper_results.json` + `results/paper_results.md`. These are **not**
paper results and are tagged as such.

## Licensing

- VL-JEPA paper text is CC-BY-4.0; official **model weights are `fair-noncommercial-research`
  (gated)** — research use only.
- `facebookresearch/vjepa2` is MIT / Apache-2.0.
- This repo is a research/reproduction effort and is not affiliated with Meta FAIR.
