"""Token-space autoregressive VLM baseline (controlled comparison for the paper).

Identical frozen V-JEPA 2 vision tower and matched data/compute, but text is
*generated* in token space (standard next-token cross-entropy) rather than
*predicted* in latent space (VL-JEPA). Parameter budget is matched to the
VL-JEPA trainable surface via weight tying + decoder depth (see config).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenSpaceVLM(nn.Module):
    """Frozen vision tower + causally-masked transformer decoder with cross-attention."""

    def __init__(self, vocab_size, vision_encoder=None, embed_dim=768, depth=6,
                 num_heads=12, dim_feedforward=None, max_len=64, tie_weights=True,
                 num_vision_tokens=576):
        super().__init__()
        self.embed_dim = embed_dim
        self.max_len = max_len
        self.num_vision_tokens = num_vision_tokens
        self.vision_encoder = vision_encoder
        if self.vision_encoder is not None:
            for p in self.vision_encoder.parameters():
                p.requires_grad_(False)
            self.vision_encoder.eval()

        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(self.token_embed.weight, std=0.02)
        self.pos_embed = nn.Parameter(torch.zeros(1, max_len, embed_dim))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        ffn = dim_feedforward or (4 * embed_dim)
        self.layers = nn.ModuleList(
            [nn.TransformerDecoderLayer(embed_dim, num_heads, dim_feedforward=ffn, batch_first=True)
             for _ in range(depth)]
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.lm_head = nn.Linear(embed_dim, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.token_embed.weight

    def vision_features(self, images):
        with torch.no_grad():
            if self.vision_encoder is not None:
                self.vision_encoder.eval()
                return self.vision_encoder(images)
            return images

    def encode_text(self, input_ids, attention_mask=None):
        """Image-free text embeddings [B, L, D] for retrieval.

        Runs the decoder stack with cross-attention to a dummy memory,
        so the representation does not depend on any image but matches
        the computational graph of the forward pass.
        """
        seq_len = input_ids.shape[1]
        x = self.token_embed(input_ids) + self.pos_embed[:, :seq_len]
        causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device), diagonal=1)
        tgt_pad = (attention_mask == 0) if attention_mask is not None else None
        
        # dummy memory to trigger cross-attention MACs matching train time
        # num_vision_tokens = (img_size / 16)^2 patches from the frozen tower
        dummy_memory = torch.zeros(input_ids.shape[0], self.num_vision_tokens, self.embed_dim, device=x.device)
        
        for layer in self.layers:
            x = layer(x, memory=dummy_memory, tgt_mask=causal,
                      tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=None)
        return self.norm(x)

    def forward(self, images, input_ids, attention_mask=None):
        with torch.no_grad():
            if self.vision_encoder is not None:
                self.vision_encoder.eval()
                vision_tokens = self.vision_encoder(images)
            else:
                vision_tokens = None

        seq_len = input_ids.shape[1]
        x = self.token_embed(input_ids) + self.pos_embed[:, :seq_len]

        causal = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=input_ids.device), diagonal=1)
        tgt_pad = (attention_mask == 0) if attention_mask is not None else None
        for layer in self.layers:
            x = layer(x, memory=vision_tokens, tgt_mask=causal,
                      tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=None)
        x = self.norm(x)
        return self.lm_head(x)
