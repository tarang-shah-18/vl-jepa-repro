import torch
import torch.nn.functional as F
from vljepa.losses import JEPALoss, baseline_loss

def test_jepa_loss():
    preds = torch.randn(2, 8, 768)
    targets = torch.randn(2, 8, 768)
    
    loss_fn = JEPALoss(vicreg_weight=0.0)
    loss = loss_fn(preds, targets)
    
    # Check shape
    assert loss.dim() == 0
    
    # Check exact math (with norm)
    pred_norm = F.normalize(preds, dim=-1, eps=1e-8)
    tgt_norm = F.normalize(targets, dim=-1, eps=1e-8)
    expected = F.smooth_l1_loss(pred_norm, tgt_norm, reduction="none").sum(dim=-1).mean()
    assert torch.allclose(loss, expected)

def test_jepa_loss_no_collapse_on_zero_pred():
    pred = torch.zeros(4, 8, 768)  # degenerate output
    tgt = torch.randn(4, 8, 768)
    loss_fn = JEPALoss(vicreg_weight=0.0)
    loss = loss_fn(pred, tgt)
    assert not torch.isnan(loss), "Loss is NaN on zero predictor output"

def test_jepa_loss_variance_penalty():
    """If all predictions are identical, loss should be high regardless of target."""
    loss_fn = JEPALoss(vicreg_weight=0.1)  # must have vicreg term active
    # All predictions identical — maximum collapse
    pred = torch.ones(4, 8, 768) * 0.5
    tgt = torch.randn(4, 8, 768)
    loss = loss_fn(pred, tgt)
    # With vicreg_weight > 0, variance penalty should push loss up
    loss_no_vicreg = JEPALoss(vicreg_weight=0.0)(pred, tgt)
    assert loss > loss_no_vicreg, "VICReg term not activating on collapsed predictions"


def test_baseline_loss():
    logits = torch.randn(2, 64, 1000)
    targets = torch.randint(0, 1000, (2, 64))
    
    loss = baseline_loss(logits, targets)
    assert loss.shape == ()
    assert loss.item() > 0
    
    # Check exact math
    expected = F.cross_entropy(logits.reshape(-1, 1000), targets.reshape(-1), reduction="mean")
    assert torch.allclose(loss, expected)
