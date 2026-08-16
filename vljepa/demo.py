"""Shared inference utilities: captioning, retrieval, open-vocab, streaming.

Used by notebooks/01_demo.ipynb, notebooks/02_eval.ipynb, and app/app.py.
All functions work on a trained scaled-down model (VLJEPA or TokenSpaceVLM)
loaded via scripts/evaluate.build_model (or vljepa.train_utils helpers).

Decoding token ids to text is delegated to an optional `tokenizer`:
  * for real data, pass a HF tokenizer (e.g. RobertaTokenizerFast) whose
    vocab matches the trained model;
  * when `tokenizer is None`, functions return token-id lists instead of
    strings, which is enough for the synthetic-shard smoke path.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from vljepa.eval.captioning import decode_parallel, greedy_generate, strip_padding


# --------------------------------------------------------------------------- #
# Captioning
# --------------------------------------------------------------------------- #
@torch.no_grad()
def describe(model, model_type, image, n_targets=8, max_gen_len=64, tokenizer=None):
    """Produce a caption for a single image tensor [C, H, W] or [C, 1, H, W].

    Returns a string (if tokenizer given) or a list of token ids.
    """
    image = to_batch(image)  # -> [1, C, 1, H, W]

    if model_type == "vljepa":
        vision_tokens = model.vision_features(image)
        pred = model.predictor(vision_tokens, n_targets)
        ids = decode_parallel(model, pred)[0]
        ids = strip_padding(ids.tolist())
    else:
        gen = greedy_generate(model, image, max_len=max_gen_len, eos_id=2)
        ids = strip_padding(gen[0])

    return _to_text(ids, tokenizer)


def to_batch(image):
    """Normalize an image tensor to [B, C, T, H, W].

    Accepts repo conventions [C, H, W], [C, T, H, W], [B, C, T, H, W].
    """
    if image.dim() == 3:            # [C, H, W]
        image = image.unsqueeze(0).unsqueeze(2)   # [1, C, 1, H, W]
    elif image.dim() == 4:          # [C, T, H, W]
        image = image.unsqueeze(0)                # [1, C, T, H, W]
    return image


def _to_text(ids, tokenizer):
    if tokenizer is None:
        return ids
    return tokenizer.decode(ids, skip_special_tokens=True)


# --------------------------------------------------------------------------- #
# Retrieval & open-vocabulary classification
# --------------------------------------------------------------------------- #
@torch.no_grad()
def embed_image(model, image):
    """[C, T, H, W] (or [C, H, W]) -> normalized [D] image embedding."""
    image = to_batch(image)
    embs = model.vision_features(image)
    return F.normalize(embs.mean(dim=1), dim=-1)[0]


@torch.no_grad()
def embed_text(model, input_ids, attention_mask):
    """[L] / [L'] ids + mask -> normalized [D] text embedding."""
    ids = input_ids.unsqueeze(0)
    amask = attention_mask.unsqueeze(0)
    embs = model.encode_text(ids, amask)
    embs = embs * amask.unsqueeze(-1)
    pooled = embs.sum(dim=1) / amask.sum(dim=1, keepdim=True).clamp(min=1)
    return F.normalize(pooled, dim=-1)[0]


@torch.no_grad()
def rank_texts(model, image, text_ids, text_masks):
    """Rank candidate texts against an image. Returns (indices, scores)."""
    img_emb = embed_image(model, image)
    text_embs = torch.stack([
        embed_text(model, t, m) for t, m in zip(text_ids, text_masks)
    ])
    scores = (img_emb @ text_embs.t())
    order = torch.argsort(scores, descending=True)
    return order.tolist(), scores[order].tolist()


@torch.no_grad()
def open_vocab_topk(model, image, prompt_ids, prompt_masks, k=5):
    """Top-k class prompts for an image. Returns list of (index, score)."""
    order, scores = rank_texts(model, image, prompt_ids, prompt_masks)
    return list(zip(order[:k], scores[:k]))


# --------------------------------------------------------------------------- #
# Semantic streaming (selective decoding)
# --------------------------------------------------------------------------- #
@torch.no_grad()
def stream_descriptions(model, frames, threshold=0.2, n_targets=8, tokenizer=None,
                        preprocess=None):
    """Emit a description only when the predicted embedding changes enough.

    frames: iterable of PIL images or raw [C, H, W] tensors. `preprocess` maps a
    frame to a [C, 1, H, W] tensor (default: assume it already is one).

    Returns list of (timestamp, text_or_ids).
    """
    sim = torch.nn.CosineSimilarity(dim=-1)
    last_emb, events = None, []
    for t, frame in enumerate(frames):
        x = preprocess(frame) if preprocess is not None else frame
        x = to_batch(x)
        vision_tokens = model.vision_features(x)
        pred = model.predictor(vision_tokens, n_targets).flatten()
        if last_emb is None or sim(pred.unsqueeze(0), last_emb.unsqueeze(0)).item() < threshold:
            last_emb = pred
            ids = decode_parallel(model, pred.view(1, n_targets, -1))[0]
            events.append((t, _to_text(strip_padding(ids.tolist()), tokenizer)))
    return events
