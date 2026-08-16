import torch
import torch.nn as nn

from vljepa.eval import captioning
from vljepa.eval.classification import embed_prompts, zero_shot_accuracy


class DummyModel(nn.Module):
    """Tiny stand-in exposing the eval API surface."""

    def __init__(self, vocab=1000, dim=768):
        super().__init__()
        self.dim = dim
        self.embed_dim = dim
        self.max_len = 32
        self.vision_encoder = None
        self.token_embed = nn.Embedding(vocab, dim)
        self.pos_embed = nn.Parameter(torch.zeros(1, 32, dim))
        self.layers = nn.ModuleList([nn.TransformerDecoderLayer(dim, 8, batch_first=True)])
        self.norm = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab, bias=False)
        self.text_encoder = nn.Module()
        self.text_encoder.token_embed = self.token_embed
        self._img_emb = None   # optional injected embeddings for deterministic tests
        self._txt_emb = None

    def vision_features(self, images):
        if self._img_emb is not None:
            return self._img_emb.unsqueeze(1)      # [B, 1, D]
        b = images.shape[0]
        return torch.randn(b, 36, self.dim)

    def encode_text(self, ids, amask=None):
        if self._txt_emb is not None:
            return self._txt_emb.unsqueeze(1)      # [P, 1, D]
        memory = torch.zeros(ids.shape[0], 36, self.dim)
        x = self.token_embed(ids)
        for layer in self.layers:
            x = layer(x, memory=memory)
        return self.norm(x)


def test_strip_padding():
    assert captioning.strip_padding([0, 5, 6, 2, 1, 1]) == [5, 6]
    assert captioning.strip_padding([1, 1]) == []


def test_bleu_perfect_and_empty():
    ref = [1, 2, 3, 4]
    assert captioning.bleu(ref, [ref]) == 1.0
    assert captioning.bleu([], [ref]) == 0.0


def test_cider_and_meteor_range():
    hyp = [1, 2, 3, 4, 5]
    ref = [1, 2, 3, 4, 5]
    assert captioning.cider(hyp, [ref]) > 0.0
    assert 0.0 <= captioning.meteor(hyp, [ref]) <= 1.0
    assert captioning.meteor([9, 9, 9], [[1, 2, 3]]) == 0.0


def test_decode_parallel_shapes():
    model = DummyModel()
    preds = torch.randn(2, 8, 768)
    ids = captioning.decode_parallel(model, preds)
    assert ids.shape == (2, 8)
    assert ids.dtype == torch.long


def test_greedy_generate_returns_within_max_len():
    model = DummyModel()
    img = torch.randn(1, 3, 1, 96, 96)
    out = captioning.greedy_generate(model, img, max_len=32, eos_id=2)
    assert isinstance(out, list) and len(out) == 1
    assert len(out[0]) <= 32


def test_zero_shot_accuracy_runs():
    model = DummyModel(dim=8)
    images = torch.randn(4, 3, 1, 96, 96)
    ids = torch.randint(0, 1000, (6, 8))
    mask = torch.ones_like(ids)
    gt = torch.tensor([0, 1, 2, 3])
    # deterministic, perfectly separable embedding space: image i == class i
    basis = torch.eye(8)
    model._txt_emb = basis[:6]
    model._img_emb = basis[gt]
    acc1, acc5, logits = zero_shot_accuracy(model, images, ids, mask, gt)
    assert acc1 == 1.0
    assert acc5 == 1.0
    assert logits.shape == (4, 6)


def test_embed_prompts_mean_pool():
    model = DummyModel()
    ids = torch.randint(0, 1000, (2, 8))
    mask = torch.ones_like(ids)
    mask[1, 4:] = 0
    embs = embed_prompts(model, ids, mask)
    assert embs.shape == (2, 768)
    assert torch.allclose(embs.norm(dim=-1), torch.ones(2), atol=1e-5)
