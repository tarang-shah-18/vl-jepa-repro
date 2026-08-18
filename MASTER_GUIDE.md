# MASTER GUIDE — VL-JEPA@Scale-Down: status, next steps, and handoff

This file is the single source of truth for completing this project. It is meant
to be handed to any agent (human or AI) so they can pick up exactly where work
left off, know what is already done, what is still required, and what only the
repo owner can do.

- Repo: `https://github.com/tarang-shah-18/vl-jepa-repro.git` (branch `main`)
- Working copy: `D:\Users\Chavan\Desktop\Proj_paper\vl-jepa-repro` (Windows, CPU-only)
- Paper: `paper/main.tex` (IEEEtran, compiles to `paper/main.pdf`)
- Complementary history: `DEVIATIONS.md` documents every divergence from the
  original execution plan and why.

---

## 1. Project overview and goal

Reproduce the **VL-JEPA** paper (arXiv:2512.10942, Meta FAIR) at small scale so
that it runs on a free **Google Colab T4 (16 GB)**. Two deliverables:

1. **Demo** — inference with the official `delong-chen/VL-JEPA` checkpoints:
   image/video understanding, image<->text retrieval, open-vocabulary
   classification, and *semantic streaming*.
2. **Paper** — a scaled-down reproduction of the paper's central controlled
   comparison (**latent-space text prediction vs. token-space generation at
   matched compute**) plus a design-space analysis (masking ratio, EMA
   momentum, multi-token prediction `N`, language-conditioned dropout LCD,
   predictor depth). Target: arXiv preprint + ML workshop.

**Final end-state of the project:** real Flickr30k numbers from a Colab T4 run
are filled into the paper's TBD tables, the PDF compiles, and the repo is
complete and pushed.

---

## 2. What is DONE (verified, committed, pushed)

Everything below is already implemented, validated on this machine, committed,
and pushed to `origin/main` (HEAD = `c9f925f`, working tree clean, **22/22
tests pass**).

### 2.1 Code and modules

| Area | Files | Status |
|---|---|---|
| Data | `vljepa/data/image_text_dataset.py`, `dataset.py`, `collate.py`, `vision_encoder.py` (frozen V-JEPA 2.1 ViT-B/16 tower, HF) | done |
| Shard builder | `scripts/build_shards.py`, `scripts/build_shards_class.py`, `scripts/make_synthetic_shards.py` | done |
| Models | `vljepa/models/vljepa.py` (text encoder + mask-token predictor + EMA target), `vljepa/models/vlm.py` (token-space baseline), `vljepa/models/masking.py` | done |
| Losses | `vljepa/losses/jepa_text_loss.py` | done |
| Train | `vljepa/train.py`, `vljepa/train_baseline.py`, `vljepa/train_utils.py` (resume-safe checkpoints, EMA, warmup) | done |
| Eval | `vljepa/eval/retrieval.py`, `captioning.py`, `classification.py` | done |
| Orchestrator | `scripts/run_all.py` — one command: data → train both models → evaluate → ablate → collect | done + locally validated |
| Results collect | `scripts/collect_results.py` — aggregates into `results/paper_results.json` + `.md` | done |
| Paper auto-fill | `scripts/update_paper_tables.py` — fills `paper/main.tex` TBDs from results; **provenance-guarded** | done |
| Efficiency | `scripts/measure_efficiency.py` → `results/efficiency_table.txt` | done |
| Gradio app | `app/app.py` (captioning, retrieval, open-vocab, streaming tabs) | done |
| Colab setup | `scripts/colab_setup.py`, `scripts/check_env.py` (GPU check warns instead of crashing) | done |
| Docs | `docs/method_notes.md` (loss formulas + hyperparameters from the paper), `DEVIATIONS.md` | done |

### 2.2 Notebooks (for Colab)

| Notebook | Purpose |
|---|---|
| `notebooks/01_demo.ipynb` | Official VL-JEPA checkpoint demo (falls back to scaled-down model) |
| `notebooks/02_eval.ipynb` | Retrieval + captioning evaluation |
| `notebooks/03_ablation.ipynb` | Design-space ablation runs |
| `notebooks/04_run_all.ipynb` | **ONE-CLICK full pipeline** (Drive mount, HF token, run_all, paper fill) |

### 2.3 Tests

`tests/` — pytest suite, **22 passing**: data (`test_data`), eval (`test_eval`),
loss (`test_loss`), masking (`test_masking`), models (`test_models`),
smoke (`test_smoke`). Run with:
```bash
python -m pytest tests -q        # 22 passed in ~30s
```

### 2.4 End-to-end validation performed

The full pipeline was run locally on CPU against **synthetic** 96px shards with
a random-init tower (`--random-tower --synthetic`), 20 training steps:
VL-JEPA and baseline both trained, evaluated (retrieval R@1/5/10),
one ablation axis (`n_targets` ∈ {1,4,8}) ran, and results collected into
`results/paper_results.json` + `results/paper_results.md` (tagged
`dataset: "synth (synthetic)"`). `notebooks/04_run_all.ipynb` was generated and
JSON-validated. This proves the *pipeline mechanics* end to end.

### 2.5 Repo hygiene

- 13 stray log/zip files removed; a flaky test fixed; all 8 commits on `main`.
- Result files renamed so synthetic artifacts are never confused with real ones
  (e.g., `results/synth_eval_vljepa.json`, `eval_vljepa_synth.json` are clearly
  synthetic).

---

## 3. What is NOT done — the critical path

Only **one** thing stands between "validated scaffold" and "finished paper":
**run the real Flickr30k experiment on a Colab T4 and fill the paper's tables.**
This cannot be done on this machine (no GPU: ~21 s/step at 384 px on CPU → weeks
for 20k steps) and cannot be automated by any agent (requires the owner's
Google account, a HF token, and acceptance of gated licenses).

The paper currently contains **`TBD`** placeholders in Table I and the
design-space table. `scripts/update_paper_tables.py` **refuses to fill them**
from synthetic/validation data, so nothing fake can leak into the manuscript.

Everything *after* the T4 run is a script call.

---

## 4. Step-by-step plan to finish

The stages are ordered. Do not skip ahead. Each stage has a
**Definition of Done (DoD)** to verify it worked.

### STAGE 0 — Preflight (agent can do, on this machine)

- [ ] Confirm working tree clean: `git status --short` (must be empty).
- [ ] Confirm HEAD: `git log --oneline -1` → `c9f925f`.
- [ ] Confirm tests pass: `python -m pytest tests -q` → 22 passed.
- [ ] Confirm the synthetic validation still runs:
      `python scripts/run_all.py --synthetic --steps 20 --ablations n_targets`
      (should complete in minutes on CPU and rewrite `results/paper_results.json`
      with `dataset: "synth (synthetic)"`).
  - If any of the above fails → fix it first; that is the agent's job.

### STAGE 1 — Human actions (ONLY the repo owner can do)

These require accounts/hardware the agent does not have. The owner must:

1. **Accept the Flickr30k license** at
   https://huggingface.co/datasets/nlphuji/flickr30k (click "Agree and access").
2. **Create an HF read token** at https://huggingface.co/settings/tokens
   (type: read).
3. *(Optional, for the official demo)* **Accept the VL-JEPA weights license** at
   https://huggingface.co/delong-chen/VL-JEPA (gated,
   `fair-noncommercial-research`).
4. **Open `notebooks/04_run_all.ipynb` in Colab**:
   - Runtime → Change runtime type → **T4 GPU**.
   - Add the token as a Colab secret named **`HF_TOKEN`**
     (Tools → Settings → Secrets).
   - Run all cells top-to-bottom.

  DoD for Stage 1: `04_run_all.ipynb` reaches the final "Fill the paper tables"
  cell without errors, and `results/paper_results.json` (inside the Drive mount,
  `/content/drive/MyDrive/vljepa/...`) shows `dataset: "flickr30k"`.

  **What the notebook does** (all resume-safe; disconnects are survivable):
  1. Mounts `/content/drive` and symlinks the repo's `runtime/` to
     `/content/drive/MyDrive/vljepa` so checkpoints/shards persist.
  2. Clones this repo and `pip install -r requirements.txt`.
  3. Runs:
     ```bash
     python scripts/run_all.py --dataset flickr30k \
         --base-dir /content/drive/MyDrive/vljepa \
         --steps 20000 --batch 16 \
         --train-images 15000 --test-images 2000 \
         --img-size 384 --max-len 64 --n-targets 8
     ```
  4. Runs `python scripts/update_paper_tables.py --paper paper/main.tex`.

  Expected wall time: **~2–3 hours** on a T4. To smoke-test first at ~10 min:
  `--steps 500 --batch 16` (will under-train; do NOT use those numbers for the
  paper).

### STAGE 2 — Collect real results back into the repo (agent can do)

After Stage 1 succeeds, the real artifacts live in
`/content/drive/MyDrive/vljepa`. The owner should download the following back
into the repo (agent can then verify and commit):

- `results/paper_results.json` (real, `dataset: "flickr30k"`) → `results/`
- `results/paper_results.md`
- `results/<dataset>_eval_vljepa.json`, `results/<dataset>_eval_baseline.json`
  (i.e., `results/flickr30k_eval_vljepa.json`,
  `results/flickr30k_eval_baseline.json`)
- Optionally the design-space ablation results JSON
- If the paper was already filled on Colab, also the updated `paper/main.tex`
  and `paper/main.pdf`

  DoD: `results/paper_results.json` contains `dataset: "flickr30k"` with both
  `runs.vljepa` and `runs.baseline` having real `recall` and `captioning`.

### STAGE 3 — Paper tables + full verification (agent can do)

- [ ] Run `python scripts/update_paper_tables.py --paper paper/main.tex`
      → must exit 0 and report which TBDs were replaced (it refuses only if
      results are synthetic; with real Flickr30k data it proceeds).
- [ ] Re-compile the paper (if TeX is available locally):
      `pdflatex -interaction=nonstopmode paper/main.tex` + `bibtex` + repeat
      (or use Overleaf). Confirm `paper/main.pdf` shows real numbers.
- [ ] Re-run `python -m pytest tests -q` → 22 passed.
- [ ] Sanity-check the headline claim: in the same table, VL-JEPA (latent-space)
      should beat or match the token-space baseline at matched compute for
      retrieval/captioning; the design-space ablations (N, EMA momentum, LCD,
      predictor depth) should show the expected trends from the paper.
- [ ] `git status` clean; commit with a message like
      "Fill paper results from real Flickr30k run".

  DoD: paper PDF contains real numbers; all 22 tests pass; repo committed.

### STAGE 4 — Final polish (agent can do, owner review)

- [ ] Review `paper/main.tex` for internal consistency (abstract, claims,
      limitations) now that real numbers exist.
- [ ] If the official VL-JEPA demo was run (owner did Stage 1 step 3), add a
      note/screenshot of the demo to the paper's appendix or repo README.
- [ ] Update `README.md` if any instructions changed.
- [ ] Push: `git push origin main`.

  DoD: everything committed and pushed; README and paper both consistent with
  the real results; `paper/main.pdf` is the final artifact.

---

## 5. What an agent CAN vs CANNOT do

**Agent CAN (no owner action needed):** write/fix any code, run local
synthetic/CPU validation, run the pytest suite, run the Gradio demo app on CPU
(`python app/app.py --ckpt-dir runtime/checkpoints_vljepa`), update docs,
commit and push to GitHub (origin is the owner's repo and `gh` is authenticated).

**Agent CANNOT (hard external blockers):** train on a GPU (no CUDA device on
this machine), download gated datasets/checkpoints (Flickr30k, VL-JEPA need the
owner's HF auth), accept licenses, run a Colab session, or produce real paper
numbers. **Never fabricate numbers** — the provenance guard in
`update_paper_tables.py` is deliberate; treat synthetic results as plumbing
tests only.

---

## 6. Key commands cheat-sheet

```bash
# tests
python -m pytest tests -q

# full pipeline on Colab T4 (owner action, ~2-3h)
python scripts/run_all.py --dataset flickr30k --base-dir /content/drive/MyDrive/vljepa \
    --steps 20000 --batch 16 --train-images 15000 --test-images 2000 \
    --img-size 384 --max-len 64 --n-targets 8

# local CPU validation (synthetic, minutes)
python scripts/run_all.py --synthetic --steps 20 --ablations n_targets --ablation-steps 20

# local CPU validation (real tiny images, torchvision CIFAR-100, no HF auth)
python scripts/run_all.py --dataset cifar100 --steps 24 --batch 8 --img-size 96 \
    --train-images 320 --test-images 80 --shard-size 64

# collect results only (if stages ran separately)
python scripts/collect_results.py --paper paper/main.tex

# fill paper tables (real results only; refuses synthetic)
python scripts/update_paper_tables.py --paper paper/main.tex

# run specific stages / skip done ones (resume after disconnect)
python scripts/run_all.py --dataset flickr30k --base-dir <drive> \
    --skip-data --skip-train-vljepa --steps 20000   # resume from ckpt
```

Useful `run_all.py` flags: `--steps`, `--batch`, `--img-size`, `--max-len`,
`--n-targets`, `--ablations {n_targets,ema,lcd,pred_depth}`, `--no-ablations`,
`--skip-data|--skip-train-vljepa|--skip-train-baseline|--skip-eval|--skip-ablation`,
`--random-tower`, `--synthetic`, `--data-builder {hf,class}`.

---

## 7. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| `update_paper_tables.py` exits with "refusing to fill paper" | Results are synthetic/validation (`dataset != flickr30k`). Run the real Colab run first. `--force` exists for dev only — never use it for the manuscript. |
| `run_all.py` skips stages on Colab reconnect | Intended — stages are idempotent and checkpoints resume. Verify artifacts exist before re-running. |
| HF dataset download error / gated | Not accepted `nlphuji/flickr30k` license, or `HF_TOKEN` secret missing/wrong. Redo Stage 1 steps 1–2. |
| CUDA out of memory on T4 | Reduce `--batch` (16 → 8) or `--img-size` (384 → 256); write-down also affects paper so keep consistent between both models. |
| `01_demo.ipynb` fails on official checkpoint | Checkpoint gated (accept license) OR it falls back to the scaled-down trained model — that is the intended fallback. |
| Colab session disconnects mid-run | Re-open notebook, run cells again; `run_all.py` resumes. Checkpoints + shards persist in `/content/drive/MyDrive/vljepa`. |
| Local run very slow | Expected on CPU. Use `--synthetic` / tiny budgets; never use local numbers for the paper. |

---

## 8. Definition of done (project-complete checklist)

- [ ] `results/paper_results.json` has `dataset: "flickr30k"` with real
      `runs.vljepa` and `runs.baseline` (retrieval + captioning).
- [ ] `paper/main.tex` Table I + design-space table contain **real** numbers
      (no `TBD`).
- [ ] `paper/main.pdf` compiles cleanly.
- [ ] `python -m pytest tests -q` → 22 passed.
- [ ] README reflects the real workflow; `DEVIATIONS.md` is current.
- [ ] Everything committed and pushed to `origin/main`.

---

*Keep this file in sync with reality — if you change the pipeline or the plan,
update this guide. It is the handoff contract for the next agent.*
