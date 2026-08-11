"""Train the scaled-down VL-JEPA text tower on image-text shards.

Run (Colab):
    python vljepa/train.py --config configs/train_vljepa_small.yaml

Resume-safe: checkpoints + a rolling CSV log land in `train.ckpt_dir` (point it at
Drive so sessions survive disconnects).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import yaml
from torch.optim import AdamW
from torch.utils.data import DataLoader

from vljepa.data.image_text_dataset import ImageTextDataset
from vljepa.data.vision_encoder import (
    FrozenVisionEncoder,
    build_frozen_encoder,
    load_vision_encoder,
)
from vljepa.losses.jepa_text_loss import text_prediction_loss
from vljepa.models.masking import make_context_mask
from vljepa.models.vljepa import VLJEPA


def cosine_schedule_with_warmup(step, max_steps, warmup_steps):
    if step < warmup_steps:
        return step / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_model(cfg, device):
    if cfg["vision"].get("pretrained", True):
        vision, _ = load_vision_encoder(
            cache_dir=cfg["vision"]["cache_dir"], device="cpu", img_size=cfg["vision"]["img_size"]
        )
    else:
        vision = build_frozen_encoder(img_size=cfg["vision"]["img_size"], device="cpu")
        transform = None
    vision_tower = FrozenVisionEncoder(vision).to(device)
    m = cfg["model"]
    model = VLJEPA(
        vocab_size=m["vocab_size"],
        vision_encoder=vision_tower,
        ema_momentum=cfg["train"]["ema_momentum"],
        embed_dim=m["embed_dim"],
        predictor_embed_dim=m["predictor_embed_dim"],
        text_depth=m["text_depth"],
        text_num_heads=m["text_num_heads"],
        predictor_depth=m["predictor_depth"],
        predictor_num_heads=m["predictor_num_heads"],
    ).to(device)
    return model, transform


def lcd_drop_prob(step, cfg):
    t = cfg["train"]
    if t["mask_drop_begin"] >= t["mask_drop_end"]:
        return t["mask_drop_begin"]
    frac = min(1.0, step / max(1, t["max_steps"]))
    return t["mask_drop_begin"] + frac * (t["mask_drop_end"] - t["mask_drop_begin"])


def save_checkpoint(model, optimizer, step, epoch, ckpt_dir, tag="latest"):
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": step,
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }
    path = ckpt_dir / f"{tag}.pt"
    torch.save(payload, path)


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


def run(cfg):
    torch.manual_seed(cfg["train"]["seed"])
    random.seed(cfg["train"]["seed"])

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _ = build_model(cfg, device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in trainable)
    print(f"[train] device={device} trainable_params={n_params:,}")

    optimizer = AdamW(trainable, lr=float(cfg["train"]["lr"]), weight_decay=float(cfg["train"]["weight_decay"]))
    step, epoch = load_checkpoint(model, optimizer, cfg["train"]["ckpt_dir"])

    ds = ImageTextDataset(Path(cfg["dataset"]["shard_dir"]), num_shards=cfg["dataset"].get("num_shards"))
    loader = DataLoader(
        ds,
        batch_size=cfg["dataset"]["batch_size"],
        shuffle=True,
        num_workers=cfg["dataset"]["num_workers"],
        drop_last=True,
        persistent_workers=False,
    )
    print(f"[train] dataset={len(ds)} samples")

    n_targets = cfg["train"]["n_targets"]
    max_steps = cfg["train"]["max_steps"]
    log_every = cfg["train"]["log_every"]
    ckpt_every = cfg["train"]["ckpt_every"]
    log_path = Path(cfg["train"]["ckpt_dir"]) / "train_log.csv"
    fields = ["step", "epoch", "loss", "lr", "grad_norm", "drop_prob"]
    g = torch.Generator(device=device).manual_seed(cfg["train"]["seed"])

    model.train()
    while step < max_steps:
        for images, input_ids, attention_mask in loader:
            if step >= max_steps:
                break
            images = images.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            seq_len = input_ids.shape[1]

            vision_tokens = model.vision_features(images)
            text_embs = model.encode_text(input_ids, attention_mask)
            with torch.no_grad():
                target_embs = model.target_text_embeddings(input_ids, attention_mask)
                target_embs = target_embs.detach()

            drop = lcd_drop_prob(step, cfg)
            ctx_mask = make_context_mask(seq_len, n_targets, drop, generator=g).to(device)

            context = torch.cat([vision_tokens, text_embs[:, ctx_mask[0]]], dim=1)
            pred = model.predictor(context, n_targets)
            targets = target_embs[:, -n_targets:]
            loss = text_prediction_loss(
                pred, targets, l1_weight=cfg["train"]["l1_weight"], cosine_weight=cfg["train"]["cosine_weight"]
            )

            optimizer.zero_grad()
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(trainable, 5.0)
            lr = cosine_schedule_with_warmup(step, max_steps, cfg["train"]["warmup_steps"])
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            optimizer.step()
            model.update_target()

            step += 1
            if step % log_every == 0:
                log_row(log_path, fields, {
                    "step": step, "epoch": epoch, "loss": f"{loss.item():.4f}",
                    "lr": f"{lr:.2e}", "grad_norm": f"{grad_norm:.3f}", "drop_prob": f"{drop:.3f}",
                })
                print(f"[train] step={step} loss={loss.item():.4f} lr={lr:.2e} drop={drop:.3f}")
            if step % ckpt_every == 0:
                save_checkpoint(model, optimizer, step, epoch, cfg["train"]["ckpt_dir"], tag="latest")
        epoch += 1

    save_checkpoint(model, optimizer, step, epoch, cfg["train"]["ckpt_dir"], tag="latest")
    print("[train] done")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to yaml config")
    args = parser.parse_args()
    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)
    run(cfg)


if __name__ == "__main__":
    main()
