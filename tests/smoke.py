"""CPU smoke test: shard -> vision features -> VL-JEPA text prediction -> loss.

Run: python tests/smoke.py
Builds a synthetic shard (no network, no checkpoint download) and runs one
training-style step end-to-end.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vljepa.data.image_text_dataset import ImageTextDataset
from vljepa.data.vision_encoder import FrozenVisionEncoder, build_frozen_encoder
from vljepa.losses.jepa_text_loss import text_prediction_loss
from vljepa.models.masking import make_context_mask
from vljepa.models.vljepa import VLJEPA


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        n, img_size, seq_len, n_targets, vocab = 8, 384, 32, 8, 1000
        shard = {
            "image": torch.rand(n, 3, 1, img_size, img_size),
            "input_ids": torch.randint(2, vocab, (n, seq_len)),
            "attention_mask": torch.ones(n, seq_len, dtype=torch.long),
        }
        torch.save(shard, tmp / "shard_00000.pt")
        ds = ImageTextDataset(tmp)
        assert len(ds) == n

        encoder = build_frozen_encoder(img_size=384, device="cpu")
        vision_tower = FrozenVisionEncoder(encoder)
        model = VLJEPA(
            vocab_size=vocab,
            vision_encoder=vision_tower,
            ema_momentum=0.996,
            embed_dim=768,
            predictor_embed_dim=384,
            text_depth=2,
            text_num_heads=8,
            predictor_depth=2,
            predictor_num_heads=8,
        )
        model.train()

        image, input_ids, attention_mask = ds[0]
        images = image.unsqueeze(0)
        ids = input_ids.unsqueeze(0)
        amask = attention_mask.unsqueeze(0)

        vision_tokens = model.vision_features(images)
        assert vision_tokens.shape[0] == 1 and vision_tokens.shape[-1] == 768

        text_embs = model.encode_text(ids, amask)
        with torch.no_grad():
            target_embs = model.target_text_embeddings(ids, amask)

        ctx_mask = make_context_mask(seq_len, n_targets, drop_prob=0.3)
        context = torch.cat([vision_tokens, text_embs[:, ctx_mask[0]]], dim=1)
        pred = model.predictor(context, n_targets)
        assert pred.shape == (1, n_targets, 768)

        targets = target_embs[:, -n_targets:]
        loss = text_prediction_loss(pred, targets)
        loss.backward()
        assert loss.item() >= 0

        model.update_target()
        print(f"[smoke] OK loss={loss.item():.4f} vision_tokens={tuple(vision_tokens.shape)} pred={tuple(pred.shape)}")


if __name__ == "__main__":
    main()
