"""JEPA-style text-embedding prediction loss.

Predictions and EMA targets are L2-normalized along the feature dim, then combined
smooth-L1 (main) + cosine (auxiliary). Exact weights to confirm from paper §3.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def text_prediction_loss(pred, target, l1_weight=1.0, cosine_weight=0.1):
    pred = F.normalize(pred, dim=-1)
    target = F.normalize(target, dim=-1)
    l1 = F.smooth_l1_loss(pred, target)
    cosine = (1.0 - (pred * target).sum(dim=-1)).mean()
    return l1_weight * l1 + cosine_weight * cosine
