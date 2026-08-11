# VL-JEPA — Method Notes

Living reference extracted from the paper (arXiv:2512.10942, v2). Fill in the
`[VERIFY]` items while re-reading Section 3 (Implementation) during Phase 0.

## Core idea

Instead of autoregressively generating text *tokens* (classical VLM), VL-JEPA predicts
**continuous embeddings** of target texts. Learning in an abstract representation space
keeps task-relevant semantics and abstracts away surface linguistic variability.

Key result to reproduce (controlled comparison, §4.1): with the *same vision encoder and
same training data*, VL-JEPA is stronger than a token-space VLM while training **~50%
fewer trainable parameters** (the vision tower is frozen).

## Architecture (1.6B total)

- **Vision tower**: V-JEPA 2 (ViT-H/2, ~1.1B), **frozen** during language training.
- **Text tower**: transformer encoder mapping tokenized text -> per-token continuous
  embeddings. This is the trained language backbone.
- **Predictor**: cross-modal transformer; produces target text embeddings conditioned on
  vision context (+ text context depending on stage).
- **Text decoder**: *lightweight, invoked only when needed* — translates predicted
  embeddings into text. Enables **selective decoding**: emits a description only when new
  semantic content appears (~2.85x fewer decode ops vs. uniform decoding).

## Training

### Stage 1 — Masked autoencoding across modalities
Jointly predict, from available context tokens of each modality:
- **Visual**: masked patch features of the vision encoder (V-JEPA 2 objective).
- **Text**: masked token embeddings of the text encoder (EMA target encoder).

Trained on video-language (+ image-text) pairs.

### Stage 2 — Masked language-conditioned prediction (multi-token prediction)
- Context = vision tokens; targets = **text embeddings predicted in parallel** (multi-token
  prediction, predict the *last N* tokens at once — no autoregression).
- **Language-conditioned dropout** (LCD): randomly mask text context tokens with a
  schedule, forcing the model to rely on the visual signal.

## Evaluation surfaces (no architecture change)

- Open-vocabulary classification (text-embedding matching)
- Text-to-video / image-text retrieval
- Discriminative VQA
- Streaming / selective decoding

Paper numbers: beats CLIP, SigLIP2, Perception Encoder on 8 video-classification + 8
video-retrieval datasets; ~par with InstructBLIP / QwenVL on GQA, TallyQA, POPE, POPEv2.

## Hyperparameters — TO VERIFY in §3

| Item | Value in paper | Our scaled-down choice |
|---|---|---|
| Text tokenizer | `[VERIFY]` (BPE from ?) | HF `roberta-base` tokenizer, random-init embeddings |
| Multi-token prediction N | `[VERIFY]` (likely 8) | start 8, ablate 1/4/8 |
| Text embedding loss | `[VERIFY]` smooth-L1 on normalized targets? | smooth-L1 + cosine |
| LCD dropout schedule | `[VERIFY]` | linear 0 -> p over first N steps |
| EMA momentum (text target) | `[VERIFY]` | 0.996 (V-JEPA convention), ablate |
| Masking ratio (text) | `[VERIFY]` | 0.3, ablate |
| Vision tower | V-JEPA 2 ViT-H/2 (frozen) | **V-JEPA 2.1 ViT-B/16 frozen** |
| Data / budget | ~630M pairs, 8 epochs | 10-20K pairs, ~50 epochs |
| Predictor depth | `[VERIFY]` | 6, ablate 3/6/12 |

## Scaled-down recipe (this repo)

1. Frozen V-JEPA 2.1 ViT-B/16 -> patch features per image.
2. Text encoder + EMA target encoder (JEPA-style targets).
3. Stage-2 objective: predictor takes vision tokens (+ LCD-masked text tokens),
   predicts last-N text token embeddings; smooth-L1/contrastive loss vs EMA targets.
4. Baseline: same vision features + matched autoregressive decoder (token cross-entropy).
   `vljepa/models/vlm.py` (`TokenSpaceVLM`): frozen tower + causal transformer decoder
   with cross-attention to vision tokens, tied input/output embeddings, next-token CE.
   Depth (5) chosen so trainable params match VL-JEPA's surface. Train with
   `vljepa/train_baseline.py --config configs/train_baseline.yaml`.
5. Eval: image<->text retrieval R@K, zero-shot classification, captioning (latent->token
   decoder + CIDEr/BLEU/METEOR), efficiency table (trainable params, FLOPs, decode latency).

## Gotchas (verified)

- The cosine LR schedule returns a *factor* in [0,1]; it must be multiplied by the base LR
  before assigning `pg["lr"]` (both `train.py` and `train_baseline.py` fixed).
- `nn.TransformerDecoderLayer` causal mask must be `triu(diag=1)` as a *bool* mask
  (PyTorch bool attn masks: `True` = blocked). Flipping it makes the decoder non-causal.
- Tied LM head: `nn.Embedding` defaults to `N(0,1)` init, which produces huge logits
  (initial CE ~350 on small vocab). `vlm.py` re-inits `token_embed` with std=0.02.
- Don't test causality in train mode: `TransformerDecoderLayer` dropout randomizes the
  output even for causally-independent positions. Use `eval()` + `no_grad()`.
- Bool vs float attn mask types: mixing bool attn_mask with bool key_padding_mask is fine
  in current torch but triggers deprecation warnings on old versions.

## Licensing

- Paper: CC-BY-4.0 (cite freely).
- Official VL-JEPA weights: `fair-noncommercial-research` (gated on HF; research only).
- vjepa2 code: MIT (usable for adaptation).
