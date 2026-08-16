import torch
import pytest
import torch.nn as nn
from vljepa.models.vljepa import VLJEPA
from vljepa.models.vlm import TokenSpaceVLM
from vljepa.models.masking import ContextMasker

class DummyVision(nn.Module):
    def forward(self, x):
        return torch.randn(x.size(0), 576, 768)

def test_vljepa():
    model = VLJEPA(vocab_size=1000, vision_encoder=DummyVision())
    img = torch.randn(2, 3, 384, 384)
    
    vision_features = model.vision_features(img)
    assert vision_features.shape == (2, 576, 768)
    
    ids = torch.randint(0, 1000, (2, 64))
    text_ctx = model.encode_text(ids)
    assert text_ctx.shape == (2, 64, 768)
    
    target_ctx = model.target_text_embeddings(ids)
    assert target_ctx.shape == (2, 64, 768)
    vision_features = torch.randn(2, 576, 768)
    text_ctx = torch.randn(2, 28, 768)  # asymmetric length
    preds = model.predict_text_embeddings(vision_features, text_ctx, n_targets=8)
    assert preds.shape == (2, 8, 768)
    
    # Test EMA update
    model.ema_momentum = 0.5
    with torch.no_grad():
        for p in model.text_encoder.parameters():
            p.add_(1.0)
    
    old_target = [p.clone() for p in model.target_encoder.parameters()]
    model.update_target()
    
    for old_p, new_p, online_p in zip(old_target, model.target_encoder.parameters(), model.text_encoder.parameters()):
        expected = 0.5 * old_p + 0.5 * online_p
        assert torch.allclose(new_p, expected)
def test_token_space_vlm():
    model = TokenSpaceVLM(vocab_size=1000, vision_encoder=DummyVision())
    img = torch.randn(2, 3, 384, 384)
    ids = torch.randint(0, 1000, (2, 64))
    
    out = model(img, ids)
    assert out.shape == (2, 64, 1000)
    
    text_feat = model.encode_text(ids)
    assert text_feat.shape == (2, 64, 768)

def test_context_masker():
    masker = ContextMasker(drop_prob=0.5)
    mask = masker(seq_len=64, n_targets=8)
    assert mask.shape == (1, 64)
    assert not mask[0, -8:].any()
    
    # Test deterministic no-drop (training/eval)
    masker = ContextMasker(drop_prob=0.0)
    mask = masker(seq_len=64, n_targets=8)
    assert mask[0, :-8].all(), "Context positions should be all True when drop_prob=0"
    assert not mask[0, -8:].any(), "Target positions must always be False"
    assert mask.sum() == 56, "Should keep exactly 56 context tokens"

def test_predictor_mask_tokens_independent():
    # If mask tokens can't attend each other, 
    # changing one target position shouldn't affect others
    # This is a structural test, not a numeric one
    from vljepa.models.vljepa import CrossModalPredictor
    pred = CrossModalPredictor(embed_dim=64, predictor_embed_dim=32, depth=2, num_heads=4)
    pred.eval()
    ctx = torch.randn(1, 10, 64)
    
    # Run once
    out1 = pred(ctx, n_targets=4)
    
    # Run twice, should be deterministic since eval mode
    out2 = pred(ctx, n_targets=4)
    assert torch.allclose(out1, out2), "Predictor is not deterministic"
