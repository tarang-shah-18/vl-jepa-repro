"""Shared training helpers (LR schedule, checkpoints, logging, vision tower, loader)."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from vljepa.data.image_text_dataset import ImageTextDataset
from vljepa.data.vision_encoder import (
    FrozenVisionEncoder,
    build_frozen_encoder,
    load_vision_encoder,
)


def cosine_schedule_with_warmup(step, max_steps, warmup_steps):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def lcd_drop_prob(step, cfg):
    t = cfg["train"]
    if t["mask_drop_begin"] >= t["mask_drop_end"]:
        return t["mask_drop_begin"]
    frac = min(1.0, step / max(1, t["max_steps"]))
    return t["mask_drop_begin"] + frac * (t["mask_drop_end"] - t["mask_drop_begin"])


def build_vision_tower(cfg, device):
    if cfg["vision"].get("pretrained", True):
        vision, _ = load_vision_encoder(
            cache_dir=cfg["vision"]["cache_dir"], device="cpu", img_size=cfg["vision"]["img_size"]
        )
    else:
        vision = build_frozen_encoder(img_size=cfg["vision"]["img_size"], device="cpu")
    return FrozenVisionEncoder(vision).to(device)


def make_loader(cfg):
    ds = ImageTextDataset(Path(cfg["dataset"]["shard_dir"]), num_shards=cfg["dataset"].get("num_shards"))
    loader = DataLoader(
        ds,
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=True,
        num_workers=cfg["dataset"]["num_workers"],
        drop_last=True,
        persistent_workers=False,
    )
    return loader, len(ds)


def save_checkpoint(model, optimizer, step, epoch, ckpt_dir, tag="latest"):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, ckpt_dir / f"{tag}.pt")


def load_checkpoint(model, optimizer, ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    path = ckpt_dir / "latest.pt"
    if not path.exists():
        return 0, 0
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    print(f"[train] resumed from {path} (step={payload['step']})")
    return payload["step"], payload.get("epoch", 0)


def log_row(log_path, fields, row):
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    new = not Path(log_path).exists()
    with open(log_path, "a", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)
