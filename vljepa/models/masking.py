"""Text-context masking for the JEPA text-prediction loss.

Two rules, mirroring VL-JEPA stage 2:
  * the last `n_targets` tokens are always targets (multi-token prediction),
  * among the remaining context tokens, a fraction `drop_prob` are dropped
    (language-conditioned dropout) so the predictor must lean on the vision
    context.
"""

from __future__ import annotations

import torch
import torch.nn as nn


def make_target_mask(seq_len, n_targets):
    """[B, L] bool mask: True for target positions (the last n_targets)."""
    target = torch.zeros(seq_len, dtype=torch.bool)
    target[-n_targets:] = True
    return target.unsqueeze(0)


def make_context_mask(seq_len, n_targets, drop_prob, generator=None):
    """[B, L] bool mask: True for kept context tokens.

    The last n_targets positions are never part of context. When
    drop_prob > 0, each context position is kept with prob (1 - drop_prob)
    (language-conditioned dropout); when drop_prob <= 0 all context tokens
    are kept. Runs on CPU so the mask is independent of the data device.
    """
    ctx = torch.rand((1, seq_len), generator=generator) < (1.0 - drop_prob)
    ctx[:, -n_targets:] = False
    if drop_prob <= 0.0:
        ctx[:, :-n_targets] = True
    return ctx


class ContextMasker(nn.Module):
    """Configurable module for LCD dropout."""
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, seq_len: int, n_targets: int, generator=None):
        """[B, L] bool mask: True for kept context tokens.

        The last n_targets positions are never part of context.
        """
        n_ctx = seq_len - n_targets
        if self.training and self.drop_prob > 0.0:
            ctx = torch.rand((1, seq_len), generator=generator, device=torch.device('cpu')) < (1.0 - self.drop_prob)
        else:
            ctx = torch.ones((1, seq_len), dtype=torch.bool)
            
        ctx[:, -n_targets:] = False
        return ctx
