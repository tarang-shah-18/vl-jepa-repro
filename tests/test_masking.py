import torch
from vljepa.models.masking import ContextMasker, make_context_mask, make_target_mask


def test_make_target_mask():
    mask = make_target_mask(64, 8)
    assert mask.shape == (1, 64)
    assert mask[0, -8:].all()
    assert not mask[0, :-8].any()


def test_make_context_mask_no_drop():
    mask = make_context_mask(64, 8, drop_prob=0.0)
    assert mask.shape == (1, 64)
    assert mask[0, :-8].all(), "all context tokens kept when drop_prob=0"
    assert not mask[0, -8:].any(), "target positions are never context"


def test_make_context_mask_drop():
    gen = torch.Generator().manual_seed(0)
    mask = make_context_mask(64, 8, drop_prob=0.5, generator=gen)
    assert not mask[0, -8:].any()
    frac = mask[0, :-8].float().mean().item()
    assert 0.1 < frac < 0.9, f"drop fraction implausible: {frac}"


def test_context_masker_module():
    masker = ContextMasker(drop_prob=0.5)
    masker.train()
    mask = masker(64, 8)
    assert mask.shape == (1, 64)
    assert not mask[0, -8:].any()

    masker.eval()
    mask_eval = masker(64, 8)
    assert mask_eval[0, :-8].all(), "eval mode must keep all context tokens"


def test_context_masker_consistency_with_function():
    """ContextMasker (train) and make_context_mask produce the same mask."""
    gen = torch.Generator().manual_seed(7)
    a = make_context_mask(64, 8, drop_prob=0.3, generator=gen)
    masker = ContextMasker(drop_prob=0.3)
    masker.train()
    gen2 = torch.Generator().manual_seed(7)
    b = masker(64, 8, generator=gen2)
    assert torch.equal(a, b)
