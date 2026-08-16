"""Scaled-down VL-JEPA model.

Reproduces the paper's trainable surface: with a *frozen* V-JEPA 2 vision tower,
only the text encoder, cross-modal predictor, and EMA target encoder are trained.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class TextEncoder(nn.Module):
    """Maps tokenized text to per-token continuous embeddings.

    TODO: a small transformer encoder (see third_party/vjepa2/src/models/utils/
    modules.py for the Block used by the vjepa2 family).
    """

    def __init__(self, vocab_size, embed_dim=768, depth=6, num_heads=12):
        super().__init__()
        self.embed_dim = embed_dim
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(embed_dim, num_heads, dim_feedforward=4*embed_dim, batch_first=True) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, input_ids, attention_mask=None):
        x = self.token_embed(input_ids)
        for layer in self.layers:
            x = layer(x, src_key_padding_mask=(attention_mask == 0) if attention_mask is not None else None)
        return self.norm(x)


class CrossModalPredictor(nn.Module):
    """Predicts target text embeddings from vision context (+ LCD-masked text context).

    Uses learned [MASK] tokens at the target positions (vjepa2-style): the mask
    tokens attend to the full context and their outputs are the predictions, so
    context length may vary freely. Mirrors `VisionTransformerPredictor`.
    """

    def __init__(self, embed_dim=768, predictor_embed_dim=384, depth=6, num_heads=12):
        super().__init__()
        self.proj = nn.Linear(embed_dim, predictor_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.layers = nn.ModuleList(
            [nn.TransformerEncoderLayer(predictor_embed_dim, num_heads, dim_feedforward=4*predictor_embed_dim, batch_first=True) for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(predictor_embed_dim)
        self.out = nn.Linear(predictor_embed_dim, embed_dim)

    def forward(self, context, n_targets):
        x = self.proj(context)
        mask = self.mask_token.expand(x.shape[0], n_targets, -1)
        x = torch.cat([x, mask], dim=1)
        
        n_context = context.shape[1]
        n_total = n_context + n_targets
        
        attn_mask = torch.zeros(n_total, n_total, device=context.device)
        attn_mask[n_context:, n_context:] = float('-inf')  # block mask->mask attention
        attn_mask[n_context:, n_context:].fill_diagonal_(0)
        
        for layer in self.layers:
            x = layer(x, src_mask=attn_mask)
        x = self.norm(x)
        return self.out(x[:, -n_targets:])


class VLJEPA(nn.Module):
    """Vision tower (frozen) + text encoder + EMA target + cross-modal predictor."""

    def __init__(self, vocab_size, vision_encoder=None, ema_momentum=0.996,
                 embed_dim=768, predictor_embed_dim=384, text_depth=6, text_num_heads=12,
                 predictor_depth=6, predictor_num_heads=12):
        super().__init__()
        self.ema_momentum = ema_momentum
        self.vision_encoder = vision_encoder
        if self.vision_encoder is not None:
            for p in self.vision_encoder.parameters():
                p.requires_grad_(False)
            self.vision_encoder.eval()

        self.text_encoder = TextEncoder(vocab_size, embed_dim=embed_dim, depth=text_depth, num_heads=text_num_heads)
        self.predictor = CrossModalPredictor(
            embed_dim=embed_dim, predictor_embed_dim=predictor_embed_dim,
            depth=predictor_depth, num_heads=predictor_num_heads,
        )
        self.target_encoder = copy.deepcopy(self.text_encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update_target(self):
        with torch.no_grad():
            for tp, p in zip(self.target_encoder.parameters(), self.text_encoder.parameters()):
                tp.data.mul_(self.ema_momentum).add_((1.0 - self.ema_momentum) * p.data)

    def vision_features(self, images):
        if self.vision_encoder is None:
            return images
        with torch.no_grad():
            self.vision_encoder.eval()
            return self.vision_encoder(images)

    def predict_text_embeddings(self, vision_tokens, text_ctx, n_targets):
        context = torch.cat([vision_tokens, text_ctx], dim=1)
        return self.predictor(context, n_targets)

    def encode_text(self, input_ids, attention_mask=None):
        return self.text_encoder(input_ids, attention_mask)

    @torch.no_grad()
    def target_text_embeddings(self, input_ids, attention_mask=None):
        return self.target_encoder(input_ids, attention_mask)
