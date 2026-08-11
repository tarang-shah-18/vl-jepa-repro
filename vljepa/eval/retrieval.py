"""Image<->text retrieval metrics over the learned joint embedding space."""

from __future__ import annotations

import torch
import torch.nn.functional as F


@torch.no_grad()
def retrieval_recall(image_embs, text_embs, k=(1, 5, 10)):
    """image_embs/text_embs: [N, D] (paired, already normalized optional)."""
    image_embs = F.normalize(image_embs, dim=-1)
    text_embs = F.normalize(text_embs, dim=-1)
    sim = image_embs @ text_embs.t()  # [N, N]
    n = sim.shape[0]
    results = {}
    for name, embs, other in (("i2t", image_embs, text_embs), ("t2i", text_embs, image_embs)):
        s = embs @ other.t()
        ranks = torch.argsort(s, dim=1, descending=True)
        correct = torch.arange(n, device=s.device).unsqueeze(1).eq(ranks)
        for kk in k:
            results[f"{name}_r@{kk}"] = correct[:, :kk].any(dim=1).float().mean().item()
    return results
