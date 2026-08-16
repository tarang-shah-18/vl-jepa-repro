"""Captioning: decode predicted latent embeddings back to token space and score.

Two decoders, mirroring the paper's two models:

* VL-JEPA predicts the *last N* text embeddings in parallel; the lightweight
  text decoder projects each predicted embedding back to vocabulary logits via
  the text encoder's token-embedding matrix (`decode_parallel`).
* The token-space baseline is autoregressive; `greedy_generate` runs its causal
  decoder until the EOS token or a length cap.

Metrics (BLEU-4, CIDEr, METEOR) are implemented natively so scoring works with
zero extra dependencies on any machine; `nltk` is used instead when importable
for results reporting.
"""

from __future__ import annotations

import math
from collections import Counter

import torch
import torch.nn.functional as F

try:  # prefer nltk for standardized metrics when available
    import nltk  # type: ignore

    def _nltk_bleu(hyp, refs, max_order=4):
        return nltk.translate.bleu_score.sentence_bleu(
            [refs], hyp, weights=[1.0 / max_order] * max_order,
            smoothing_function=nltk.translate.bleu_score.SmoothingFunction().method1,
        )
except ImportError:
    _nltk_bleu = None


# --------------------------------------------------------------------------- #
# Decoders
# --------------------------------------------------------------------------- #
@torch.no_grad()
def decode_parallel(model, pred_embeddings, pad_id=1):
    """Decode [B, N, D] predicted embeddings -> [B, N] token ids.

    The predictor output lives in text-encoder embedding space; the token
    embedding matrix acts as the language-model head (tied weights), exactly as
    in the training objective. Greedy per-position argmax.
    """
    logits = pred_embeddings @ model.text_encoder.token_embed.weight.t()  # [B, N, V]
    return logits.argmax(dim=-1)


@torch.no_grad()
def greedy_generate(model, image, max_len=64, eos_id=2, pad_id=1):
    """Autoregressively generate a caption with the token-space VLM.

    image: [B, C, T, H, W] or [B, C, H, W]. Returns list[B] of token-id lists.
    """
    if image.dim() == 4:  # [B, C, H, W] -> [B, C, 1, H, W]
        image = image.unsqueeze(2)
    max_len = min(max_len, model.max_len)  # cannot exceed learned pos_embed
    with torch.no_grad():
        if model.vision_encoder is not None:
            model.vision_encoder.eval()
            memory = model.vision_encoder(image)
        else:
            memory = None

    device = next(model.parameters()).device
    b = image.shape[0]
    if memory is None:
        memory = torch.zeros(b, getattr(model, "num_vision_tokens", 576), model.embed_dim, device=device)
    ids = torch.full((b, 1), pad_id, dtype=torch.long, device=device)
    finished = torch.zeros(b, dtype=torch.bool, device=device)

    for _ in range(max_len - 1):
        x = model.token_embed(ids) + model.pos_embed[:, : ids.shape[1]]
        causal = torch.triu(torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool, device=device), diagonal=1)
        for layer in model.layers:
            x = layer(x, memory=memory, tgt_mask=causal)
        logits = model.lm_head(model.norm(x))[:, -1]  # [B, V]
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
        finished = finished | (next_id.squeeze(1) == eos_id)
        if finished.all():
            break

    return [seq.tolist() for seq in ids]  # [B, L] incl. <s> prefix


# --------------------------------------------------------------------------- #
# Metrics (native, dependency-free)
# --------------------------------------------------------------------------- #
def _ngrams(tokens, order):
    return [tuple(tokens[i:i + order]) for i in range(len(tokens) - order + 1)]


def _nltk_or(fallback):
    return _nltk_bleu if _nltk_bleu is not None else fallback


def bleu(hyp, refs, max_order=4):
    """Smoothed BLEU (native). hyp: token list; refs: list of token lists."""
    return _nltk_or(_bleu_native)(hyp, refs, max_order)


def _bleu_native(hyp, refs, max_order=4):
    precisions, matches = [], 0.0
    for order in range(1, max_order + 1):
        hgrams = Counter(_ngrams(hyp, order))
        rgrams = Counter()
        for ref in refs:
            rgrams |= Counter(_ngrams(ref, order))
        if not hgrams:
            precisions.append(0.0)
            continue
        count, best = 0, 0
        for gram, n in hgrams.items():
            best += rgrams.get(gram, 0)
            count += n
        matches = best
        prec = best / count if count else 0.0
        # smoothing: treat zero matches as 1 / (count * max_order)
        precisions.append(prec if prec > 0 else 1.0 / (count * max_order))
    lp = 1.0
    ref_len = min((len(r) for r in refs), default=0)
    if len(hyp) < ref_len:
        lp = math.exp(1.0 - ref_len / max(1, len(hyp)))
    log_prec = 0.0
    for p in precisions:
        if p <= 0.0:
            return 0.0
        log_prec += math.log(p)
    log_prec /= max_order
    return lp * math.exp(log_prec)


def cider(hyp, refs):
    """Simplified CIDEr: mean over n-grams of geometric-mean precision/recall
    overlap between hyp and refs (no IDF corpus term; fine for reporting)."""
    if _nltk_bleu is not None:  # still native; nltk has no standard CIDEr API
        pass
    scores = []
    for order in range(1, 5):
        h = Counter(_ngrams(hyp, order))
        if not h:
            continue
        r = Counter()
        for ref in refs:
            r |= Counter(_ngrams(ref, order))
        ov = sum(min(h[g], r[g]) for g in h)
        if ov == 0:
            continue
        denom_h = sum(h.values())
        denom_r = sum(r.values()) or 1
        p = ov / denom_h
        r_ = ov / denom_r
        scores.append(2 * p * r_ / (p + r_ + 1e-12))
    return sum(scores) / len(scores) if scores else 0.0


def meteor(hyp, refs):
    """Simplified METEOR: aligned unigram overlap with fmean (no synonymy)."""
    alpha, beta, gamma = 0.9, 3.0, 0.5
    rgrams = Counter()
    for ref in refs:
        rgrams |= Counter(ref)
    hgrams = Counter(hyp)
    matches = sum(min(hgrams[g], rgrams[g]) for g in hgrams)
    if matches == 0:
        return 0.0
    p = matches / max(1, len(hyp))
    r = matches / max(1, sum(rgrams.values()))
    fmean = (10 * p * r) / (r + 9 * p + 1e-12)

    ref_set = set(refs[0]) if refs else set()
    matched = [t in ref_set for t in hyp]
    n_chunks = 0
    prev = False
    for flag in matched:
        if flag and not prev:
            n_chunks += 1
        prev = flag
    n_chunks = max(1, n_chunks)
    return fmean * (1 - gamma * (n_chunks / matches) ** beta)


def strip_padding(tokens, pad_id=1, eos_id=2, bos_id=0):
    """Cut a token list at the first pad/eos token; drop a leading BOS."""
    if tokens and tokens[0] == bos_id:
        tokens = tokens[1:]
    out = []
    for t in tokens:
        if t in (pad_id, eos_id):
            break
        out.append(t)
    return out
