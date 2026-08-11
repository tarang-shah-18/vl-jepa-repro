"""Text-context masking for the JEPA text-prediction loss.

Two rules, mirroring VL-JEPA stage 2:
  * the last `n_targets` tokens are always targets (multi-token prediction),
  * among the remaining context tokens, a fraction `drop_prob` are dropped
    (language-conditioned dropout) so the predictor must lean on the vision
    context.
"""

from __future__ import annotations

import torch


def make_target_mask(seq_len, n_targets):
    """[B, L] bool mask: True for target positions (the last n_targets)."""
    target = torch.zeros(seq_len, dtype=torch.bool)
    target[-n_targets:] = True
    return target.unsqueeze(0)


def make_context_mask(seq_len, n_targets, drop_prob, generator=None):
    """[B, L] bool mask: True for kept context tokens.

    The last n_targets positions are never part of context.
    """
    n_ctx = seq_len - n_targets
    ctx = torch.rand((1, seq_len), generator=generator) < (1.0 - drop_prob)
    ctx[:, -n_targets:] = False
    return ctx
