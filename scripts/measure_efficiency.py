"""Parameter + FLOPs measurement for the paper's efficiency table.

Uses arch-identical random vision weights (no 1.6GB download needed) and a
forward-hook MAC counter over Linear / Conv / MultiheadAttention. FLOPs ~= 2x
MACs. Reports trainable vs frozen params and per-module MACs per example.

Run: python scripts/measure_efficiency.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import yaml

from vljepa.models.masking import ContextMasker
from vljepa.models.vljepa import VLJEPA
from vljepa.models.vlm import TokenSpaceVLM
from vljepa.train_utils import build_vision_tower


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def macs_of(module, fn, args=()):
    """MACs accumulated over module's forward hooks while running fn(*args)."""
    macs = 0

    def counter(m, inp, out):
        nonlocal macs
        x = inp[0]
        if isinstance(m, nn.Linear):
            macs += x.numel() * m.out_features
        elif isinstance(m, (nn.Conv2d, nn.Conv3d)):
            macs += out.numel() * m.weight[0].numel()
        elif isinstance(m, nn.MultiheadAttention):
            q, k, v = inp[0], inp[1], inp[2]
            L_q, D = q.shape[1] if q.dim() == 3 else q.shape[0], q.shape[-1]
            L_k = k.shape[1] if k.dim() == 3 else k.shape[0]
            # Q proj, out proj
            macs += 2 * L_q * D * D
            # K, V proj
            macs += 2 * L_k * D * D
            # Q * K^T and Scores * V
            macs += 2 * L_q * L_k * D

    handles = [m.register_forward_hook(counter) for m in module.modules()]
    with torch.no_grad():
        fn(*args)
    for h in handles:
        h.remove()
    return macs


def build(cfg, cls, vision_tower):
    m = cfg["model"]
    if cls is VLJEPA:
        return VLJEPA(
            vocab_size=m["vocab_size"], vision_encoder=vision_tower,
            ema_momentum=cfg["train"]["ema_momentum"], embed_dim=m["embed_dim"],
            predictor_embed_dim=m["predictor_embed_dim"], text_depth=m["text_depth"],
            text_num_heads=m["text_num_heads"], predictor_depth=m["predictor_depth"],
            predictor_num_heads=m["predictor_num_heads"],
        )
    return TokenSpaceVLM(
        vocab_size=m["vocab_size"], vision_encoder=vision_tower, embed_dim=m["embed_dim"],
        depth=m["decoder_depth"], num_heads=m["decoder_num_heads"],
        dim_feedforward=m.get("dim_feedforward"), max_len=m["max_len"], tie_weights=m["tie_weights"],
        num_vision_tokens=(cfg["vision"]["img_size"] // 16) ** 2,
    )


def main():
    with open("configs/train_vljepa_small.yaml") as fh:
        cfg_j = yaml.safe_load(fh)
    with open("configs/train_baseline.yaml") as fh:
        cfg_b = yaml.safe_load(fh)
    for cfg in (cfg_j, cfg_b):
        cfg["vision"]["pretrained"] = False  # random weights, identical architecture

    torch.manual_seed(0)
    vision = build_vision_tower(cfg_j, "cpu")
    seq_len, n_targets = 64, 8
    images = torch.randn(1, 3, 1, 384, 384)
    ids = torch.randint(2, 1000, (1, seq_len))
    amask = torch.ones(1, seq_len, dtype=torch.long)

    Path("results").mkdir(exist_ok=True)
    out_lines = []

    for name, cfg, cls in (("VL-JEPA", cfg_j, VLJEPA), ("token-space baseline", cfg_b, TokenSpaceVLM)):
        model = build(cfg, cls, vision).eval()
        total, trainable = count_parameters(model)
        frozen = total - trainable

        vision_macs = macs_of(vision, lambda im: vision(im), (images,))

        if cls is VLJEPA:
            enc_macs = macs_of(model, lambda i, m: model.encode_text(i, m), (ids, amask))
            tgt_macs = macs_of(model, lambda i, m: model.target_text_embeddings(i, m), (ids, amask))
            ctx_masker = ContextMasker(drop_prob=0.0)
            ctx = ctx_masker(seq_len, n_targets, generator=torch.Generator().manual_seed(0))
            context = torch.cat([model.vision_features(images), model.encode_text(ids, amask)[:, ctx[0]]], dim=1)
            pred_macs = macs_of(model, lambda c, n: model.predictor(c, n), (context, n_targets))
            
            train_text_macs = enc_macs + tgt_macs + pred_macs
            infer_text_macs = enc_macs + pred_macs
            parts = f"enc={enc_macs / 1e9:.2f}G + ema={tgt_macs / 1e9:.2f}G + pred={pred_macs / 1e9:.2f}G"
        else:
            text_total = macs_of(model, lambda i, m: model.encode_text(i, m), (ids, amask))
            train_text_macs = text_total
            infer_text_macs = text_total
            parts = f"decoder={text_total / 1e9:.2f}G"

        train_macs = vision_macs + train_text_macs
        infer_macs = vision_macs + infer_text_macs

        lines = [
            f"\n{name}  (params total={total:,}  trainable={trainable:,}  frozen={frozen:,})",
            f"  vision:  {vision_macs / 1e9:.2f}G MACs",
            f"  text:    {parts}",
            f"  Training GFLOPs:   {2 * train_macs / 1e9:.2f} per example",
            f"  Inference GFLOPs:  {2 * infer_macs / 1e9:.2f} per example"
        ]
        
        for line in lines:
            print(line)
            out_lines.append(line)

    with open("results/efficiency_table.txt", "w") as fh:
        fh.write("\n".join(out_lines) + "\n")

if __name__ == "__main__":
    main()
