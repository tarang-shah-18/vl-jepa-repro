"""Train the token-space autoregressive VLM baseline on the same shards.

Controlled comparison for the paper: same frozen V-JEPA 2 tower, same data and
optimizer budget, but text is decoded in token space (next-token CE) instead of
predicted in latent space (VL-JEPA).

Run (Colab):
    python vljepa/train_baseline.py --config configs/train_baseline.yaml
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from torch.optim import AdamW

from vljepa.models.vlm import TokenSpaceVLM
from vljepa.train_utils import (
    build_vision_tower,
    cosine_schedule_with_warmup,
    load_checkpoint,
    log_row,
    make_loader,
    save_checkpoint,
)


def build_model(cfg, device):
    vision_tower = build_vision_tower(cfg, device)
    m = cfg["model"]
    model = TokenSpaceVLM(
        vocab_size=m["vocab_size"],
        vision_encoder=vision_tower,
        embed_dim=m["embed_dim"],
        depth=m["decoder_depth"],
        num_heads=m["decoder_num_heads"],
        dim_feedforward=m.get("dim_feedforward"),
        max_len=m["max_len"],
        tie_weights=m["tie_weights"],
        num_vision_tokens=(cfg["vision"]["img_size"] // 16) ** 2,
    ).to(device)
    return model


def run(cfg):
    torch.manual_seed(cfg["train"]["seed"])
    random.seed(cfg["train"]["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"[train_baseline] device={device} trainable_params={n_params:,}")

    optimizer = AdamW(trainable, lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    base_lr = float(cfg["train"]["lr"])
    step, epoch = load_checkpoint(model, optimizer, cfg["train"]["ckpt_dir"])

    loader, n_samples = make_loader(cfg)
    print(f"[train_baseline] dataset={n_samples} samples")

    max_steps = cfg["train"]["max_steps"]
    log_every = cfg["train"]["log_every"]
    ckpt_every = cfg["train"]["ckpt_every"]
    log_path = Path(cfg["train"]["ckpt_dir"]) / "train_log.csv"
    fields = ["step", "epoch", "loss", "ppl", "lr", "grad_norm"]

    model.train()
    while step < max_steps:
        for images, input_ids, attention_mask in loader:
            if step >= max_steps:
                break
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            logits = model(images, input_ids, attention_mask)  # [B, L, V]
            logits = logits[:, :-1].reshape(-1, logits.shape[-1])
            labels = input_ids[:, 1:].contiguous()
            labels = labels.masked_fill(attention_mask[:, 1:] == 0, -100).reshape(-1)
            loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-100)

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            lr = base_lr * cosine_schedule_with_warmup(step, max_steps, cfg["train"]["warmup_steps"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.step()

            step += 1
            if step % log_every == 0:
                log_row(log_path, fields, {
                    "step": step, "epoch": epoch, "loss": f"{loss.item():.4f}",
                    "ppl": f"{math.exp(loss.item()):.3f}", "lr": f"{lr:.2e}",
                    "grad_norm": f"{grad_norm:.3f}",
                })
                print(f"[train_baseline] step={step} loss={loss.item():.4f} ppl={math.exp(loss.item()):.3f} lr={lr:.2e}")
            if step % ckpt_every == 0:
                save_checkpoint(model, optimizer, step, epoch, cfg["train"]["ckpt_dir"], tag="latest")
        epoch += 1

    save_checkpoint(model, optimizer, step, epoch, cfg["train"]["ckpt_dir"], tag="latest")
    print("[train_baseline] done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to yaml config")
    args = parser.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    run(cfg)


if __name__ == "__main__":
    main()
