"""Zero-shot / open-vocabulary classification via embedding-space matching.

Given image features and per-class prompt embeddings, an image is classified by
the class whose text embedding is most similar. The API takes *pre-tokenized*
prompts so it stays tokenizer-agnostic:

    enc = tokenizer(prompts, padding=True, return_tensors="pt")
    acc1, acc5 = zero_shot_accuracy(
        model, images, enc["input_ids"], enc["attention_mask"], gt_labels
    )

For VL-JEPA the text representation is the mean (attention-masked) token
embedding of the text encoder; for the token-space baseline it is the mean
pooled decoder output from `encode_text`.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def embed_prompts(model, prompt_ids, prompt_mask):
    """[P, L, D] mean-pooled, L2-normalized prompt embeddings."""
    embs = model.encode_text(prompt_ids, prompt_mask)  # [P, L, D]
    embs = embs * prompt_mask.unsqueeze(-1)
    embs = embs.sum(dim=1) / prompt_mask.sum(dim=1, keepdim=True).clamp(min=1)
    return F.normalize(embs, dim=-1)


@torch.no_grad()
def embed_images(model, images):
    """[B, N, D] -> mean-pooled, L2-normalized [B, D] image embeddings."""
    embs = model.vision_features(images)
    embs = embs.mean(dim=1)
    return F.normalize(embs, dim=-1)


@torch.no_grad()
def zero_shot_accuracy(model, images, prompt_ids, prompt_mask, gt_labels):
    """Top-1 / top-5 zero-shot accuracy over a class prompt set.

    images: [B, C, T, H, W]; prompt_ids/prompt_mask: [P, L] (tokenizer output);
    gt_labels: [B] long tensor indexing the class row in prompt_ids.
    """
    text_embs = embed_prompts(model, prompt_ids, prompt_mask)   # [P, D]
    image_embs = embed_images(model, images)                    # [B, D]
    logits = image_embs @ text_embs.t()                         # [B, P]
    order = torch.argsort(logits, descending=True, dim=1)
    top1 = order[:, 0]
    top5_hit = torch.eq(order[:, :5], gt_labels.unsqueeze(1)).any(dim=1)
    acc1 = (top1 == gt_labels).float().mean().item()
    acc5 = top5_hit.float().mean().item()
    return acc1, acc5, logits
