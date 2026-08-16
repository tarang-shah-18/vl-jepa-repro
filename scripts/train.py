"""Skeleton training loop for Phase 2 verification and Phase 4 execution."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
import time
import math

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
import yaml
import wandb

from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from vljepa.models.masking import ContextMasker
from vljepa.models.vljepa import VLJEPA
from vljepa.models.vlm import TokenSpaceVLM
from vljepa.losses import JEPALoss, baseline_loss
from vljepa.train_utils import build_vision_tower, cosine_schedule_with_warmup
from vljepa.data.dataset import CC3MDataset
from vljepa.data.collate import cc3m_collate_fn

def train_step_vljepa(model, images, ids, amask, ctx_masker, n_targets, optimizer):
    model.train()
    optimizer.zero_grad()
    
    seq_len = ids.shape[1]
    vision_features = model.vision_features(images)
    
    ctx_mask = ctx_masker(seq_len, n_targets)
    text_ctx = model.encode_text(ids, amask)
    text_ctx_filtered = text_ctx[ctx_mask.expand(text_ctx.shape[0], -1)].reshape(text_ctx.shape[0], -1, text_ctx.shape[-1])
    
    preds = model.predict_text_embeddings(vision_features, text_ctx_filtered, n_targets)
    
    with torch.no_grad():
        target_embs = model.target_text_embeddings(ids, amask)
        target_embs = target_embs[:, -n_targets:]
        
    pred_norm = torch.nn.functional.normalize(preds, dim=-1, eps=1e-8)
    tgt_norm = torch.nn.functional.normalize(target_embs, dim=-1, eps=1e-8)
    
    reg_loss = torch.nn.functional.smooth_l1_loss(pred_norm, tgt_norm, reduction="none").sum(dim=-1).mean()
    
    pred_flat = pred_norm.reshape(-1, pred_norm.shape[-1])
    std = torch.sqrt(pred_flat.var(dim=0) + 1e-4)
    var_loss = torch.mean(torch.nn.functional.relu(1 - std))
    
    vicreg_weight = 0.1
    loss = reg_loss + vicreg_weight * var_loss
    
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    
    model.update_target()
    
    return loss.item(), reg_loss.item(), var_loss.item(), grad_norm

def train_step_baseline(model, images, ids, amask, optimizer):
    model.train()
    optimizer.zero_grad()
    logits = model(images, ids, amask)
    loss = baseline_loss(logits[:, :-1], ids[:, 1:])
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return loss.item(), 0.0, 0.0, grad_norm

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["vljepa", "baseline"], default="vljepa")
    parser.add_argument("--overfit", action="store_true")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    parser.add_argument("--sanity_check", action="store_true", help="Run 10 steps on GPU with real dataloader")
    parser.add_argument("--override", action="append", default=[], help="Override config values (e.g. train.mask_ratio=0.25)")
    args = parser.parse_args()

    if args.model == "vljepa":
        with open("configs/train_vljepa_small.yaml") as fh:
            cfg = yaml.safe_load(fh)
        cls = VLJEPA
    else:
        with open("configs/train_baseline.yaml") as fh:
            cfg = yaml.safe_load(fh)
        cls = TokenSpaceVLM

    cfg["vision"]["pretrained"] = not args.overfit
    
    for override in args.override:
        k, v = override.split("=")
        parts = k.split(".")
        d = cfg
        for part in parts[:-1]:
            d = d[part]
        try:
            v = int(v)
        except ValueError:
            try:
                v = float(v)
            except ValueError:
                pass
        d[parts[-1]] = v
        
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cuda":
        torch.cuda.empty_cache()
        mem_free = torch.cuda.get_device_properties(0).total_memory - torch.cuda.memory_allocated()
        print(f"Free GPU memory before training: {mem_free / 1e9:.1f} GB")
        assert mem_free > 8e9, f"Insufficient GPU memory: {mem_free/1e9:.1f}GB free"

    vision = build_vision_tower(cfg, device)
    
    m = cfg["model"]
    if cls is VLJEPA:
        model = VLJEPA(
            vocab_size=m["vocab_size"], vision_encoder=vision,
            ema_momentum=cfg["train"]["ema_momentum"], embed_dim=m["embed_dim"],
            predictor_embed_dim=m["predictor_embed_dim"], text_depth=m["text_depth"],
            text_num_heads=m["text_num_heads"], predictor_depth=m["predictor_depth"],
            predictor_num_heads=m["predictor_num_heads"],
        ).to(device)
    else:
        model = TokenSpaceVLM(
            vocab_size=m["vocab_size"], vision_encoder=vision, embed_dim=m["embed_dim"],
            depth=m["decoder_depth"], num_heads=m["decoder_num_heads"],
            dim_feedforward=m.get("dim_feedforward"), max_len=m["max_len"], tie_weights=m["tie_weights"],
            num_vision_tokens=(cfg["vision"]["img_size"] // 16) ** 2,
        ).to(device)
        
    lr = cfg["train"]["lr"] if "train" in cfg and "lr" in cfg["train"] else 1e-4
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    
    max_steps = cfg["train"]["max_steps"]
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: cosine_schedule_with_warmup(step, max_steps, max_steps // 10))

    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_step = ckpt["step"]
        print(f"Resumed from step {start_step}")

    if not args.overfit and not args.sanity_check:
        run_name = f"{args.model}-seed42-{max_steps}steps"
        wandb.init(project="vl-jepa-scaledown", name=run_name, config=cfg)

    ctx_masker = ContextMasker(drop_prob=0.1) if args.model == "vljepa" else None

    if args.overfit:
        print(f"Running {args.model} overfit test (50 steps)...")
        B, seq_len = 2, 64
        images = torch.randn(B, 3, 1, 384, 384).to(device)
        ids = torch.randint(0, m["vocab_size"], (B, seq_len)).to(device)
        amask = torch.ones(B, seq_len, dtype=torch.long).to(device)
        
        for step in range(50):
            if args.model == "vljepa":
                loss, reg, var, grad = train_step_vljepa(model, images, ids, amask, ctx_masker, 8, optimizer)
            else:
                loss, reg, var, grad = train_step_baseline(model, images, ids, amask, optimizer)
            print(f"Step {step+1:02d}: Loss = {loss:.4f} (reg={reg:.4f}, var={var:.4f})")
        return

    # Real training path
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    def text_transform(caption):
        return tokenizer(
            caption,
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        
    from torchvision import transforms
    vision_transform = transforms.Compose([
        transforms.Resize(384),
        transforms.CenterCrop(384),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
        
    dataset = CC3MDataset(
        data_dir="data/cc3m_100k",
        transform=vision_transform,
        tokenizer=text_transform,
    )
    
    num_workers = cfg["dataset"].get("num_workers", 0)
    batch_size = cfg["dataset"].get("batch_size", 32)
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=cc3m_collate_fn,
        pin_memory=(num_workers > 0),
        drop_last=True,
        persistent_workers=(num_workers > 0),
    )
    
    print(f"Starting {'sanity check' if args.sanity_check else 'training'} for {args.model}")
    step = start_step
    
    loader_iter = iter(loader)
    start_time = time.time()
    
    while step < max_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            loader_iter = iter(loader)
            batch = next(loader_iter)
            
        images, ids, amask = [t.to(device) for t in batch]
        
        if args.model == "vljepa":
            loss, reg, var, grad = train_step_vljepa(model, images, ids, amask, ctx_masker, 8, optimizer)
        else:
            loss, reg, var, grad = train_step_baseline(model, images, ids, amask, optimizer)
            
        scheduler.step()
        
        if step % 100 == 0 and not args.sanity_check:
            wandb.log({
                "loss": loss,
                "lr": scheduler.get_last_lr()[0],
                "grad_norm": grad.item() if grad is not None else 0.0,
                "step": step,
            })
            if args.model == "vljepa":
                wandb.log({"reg_loss": reg, "var_loss": var, "step": step})
                
        if step % 10000 == 0 and step > 0 and not args.sanity_check:
            Path("checkpoints").mkdir(exist_ok=True)
            ckpt_path = f"checkpoints/{args.model}_step{step:06d}.pt"
            torch.save({
                "step": step,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "config": cfg,
                "loss": loss,
            }, ckpt_path)
            print(f"Saved checkpoint: {ckpt_path}")
            
        step += 1
        
        if args.sanity_check:
            print(f"Step {step}: Loss = {loss:.4f} (reg={reg:.4f}, var={var:.4f})")
            if step >= 10:
                elapsed = time.time() - start_time
                print(f"Sanity check complete. 10 steps in {elapsed:.1f}s ({10/elapsed:.1f} steps/s)")
                break

if __name__ == "__main__":
    main()
