import torch
import torch.nn.functional as F

class JEPALoss(torch.nn.Module):
    """Latent-space loss with VICReg-style variance penalty to prevent collapse."""
    def __init__(self, vicreg_weight: float = 0.1):
        super().__init__()
        self.vicreg_weight = vicreg_weight

    def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Normalize representations
        pred_norm = F.normalize(predictions, dim=-1, eps=1e-8)
        tgt_norm = F.normalize(targets, dim=-1, eps=1e-8)
        
        # Sum over embedding dimension, mean over batch/sequence
        reg_loss = F.smooth_l1_loss(pred_norm, tgt_norm, reduction="none").sum(dim=-1).mean()
        
        if self.vicreg_weight > 0:
            # Flatten B and L dims to compute variance across all batch/seq items
            pred_flat = pred_norm.reshape(-1, pred_norm.shape[-1])
            std = torch.sqrt(pred_flat.var(dim=0) + 1e-4)
            var_loss = torch.mean(F.relu(1 - std))
            loss = reg_loss + self.vicreg_weight * var_loss
            print(f"  reg={reg_loss:.4f}  var={var_loss:.4f}  total={loss:.4f}")
        else:
            loss = reg_loss
            
        return loss

def baseline_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Standard Cross-Entropy loss for token prediction.
    
    Args:
        logits: [B, L, vocab_size] unnormalized log probabilities.
        targets: [B, L] long tensor of token IDs.
        
    Returns:
        Scalar loss tensor.
    """
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), 
        targets.reshape(-1), 
        reduction="mean"
    )

__all__ = ["JEPALoss", "baseline_loss"]
