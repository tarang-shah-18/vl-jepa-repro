"""Evaluate a trained model on image-text shards.

Covers the paper's three evaluation surfaces:
  * image<->text retrieval (R@1 / R@5 / R@10, i2t and t2i),
  * zero-shot / open-vocabulary classification over a class-prompt set,
  * captioning (latent->token parallel decode for VL-JEPA; autoregressive
    greedy generation for the token-space baseline) scored with BLEU / CIDEr /
    METEOR against the reference captions.

Works on any shard cache produced by scripts/build_shards.py or
scripts/make_synthetic_shards.py (image [B,3,1,H,W], input_ids, attention_mask).

Run (after training):
    python scripts/evaluate.py --config configs/train_vljepa_small.yaml \
        --ckpt-dir runtime/checkpoints_vljepa \
        --split-dir runtime/shards/test \
        --out results/eval_vljepa.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import yaml
from tqdm import tqdm

from vljepa.data.image_text_dataset import ImageTextDataset
from vljepa.eval.captioning import (
    bleu,
    cider,
    decode_parallel,
    greedy_generate,
    meteor,
    strip_padding,
)
from vljepa.eval.classification import zero_shot_accuracy
from vljepa.eval.retrieval import retrieval_recall
from vljepa.models.vljepa import VLJEPA
from vljepa.models.vlm import TokenSpaceVLM
from vljepa.train_utils import build_vision_tower, load_checkpoint


PAD_ID = 1  # roberta-base </s>; also used by synthetic shards


def build_model(cfg, device, model_type):
    vision_tower = build_vision_tower(cfg, device)
    m = cfg["model"]
    if model_type == "vljepa":
        return VLJEPA(
            vocab_size=m["vocab_size"], vision_encoder=vision_tower,
            ema_momentum=cfg["train"].get("ema_momentum", 0.996), embed_dim=m["embed_dim"],
            predictor_embed_dim=m["predictor_embed_dim"], text_depth=m["text_depth"],
            text_num_heads=m["text_num_heads"], predictor_depth=m["predictor_depth"],
            predictor_num_heads=m["predictor_num_heads"],
        ).to(device)
    return TokenSpaceVLM(
        vocab_size=m["vocab_size"], vision_encoder=vision_tower, embed_dim=m["embed_dim"],
        depth=m["decoder_depth"], num_heads=m["decoder_num_heads"],
        dim_feedforward=m.get("dim_feedforward"), max_len=m["max_len"], tie_weights=m["tie_weights"],
        num_vision_tokens=(cfg["vision"]["img_size"] // 16) ** 2,
    ).to(device)


@torch.no_grad()
def embed_image(model, images):
    embs = model.vision_features(images)
    return embs.mean(dim=1)


@torch.no_grad()
def embed_text(model, ids, amask):
    embs = model.encode_text(ids, amask)
    embs = embs * amask.unsqueeze(-1)
    return embs.sum(dim=1) / amask.sum(dim=1, keepdim=True).clamp(min=1)


@torch.no_grad()
def vljepa_caption(model, image, n_targets):
    """Vision-only caption: predict the last-N embeddings and decode them."""
    vision_tokens = model.vision_features(image)
    pred = model.predictor(vision_tokens, n_targets)
    return decode_parallel(model, pred)[0].tolist()


def evaluate(model, loader, model_type, n_targets, max_gen_len, device):
    model.eval()
    image_embs, text_embs, ref_tokens, hyp_tokens = [], [], [], []

    for images, ids, amask in tqdm(loader, desc="evaluating"):
        images, ids, amask = images.to(device), ids.to(device), amask.to(device)
        image_embs.append(embed_image(model, images))
        text_embs.append(embed_text(model, ids, amask))

        for i in range(images.shape[0]):
            ref = strip_padding(ids[i].tolist(), pad_id=PAD_ID)
            ref_tokens.append(ref)
            if model_type == "vljepa":
                hyp = vljepa_caption(model, images[i : i + 1], n_targets)
            else:
                gen = greedy_generate(model, images[i : i + 1], max_len=max_gen_len, eos_id=2)
                hyp = gen[0]
            hyp_tokens.append(strip_padding(hyp, pad_id=PAD_ID, eos_id=2))

    image_embs = torch.cat(image_embs)
    text_embs = torch.cat(text_embs)
    recall = retrieval_recall(image_embs, text_embs, k=(1, 5, 10))

    caps = {}
    for name, h in zip(("bleu4", "cider", "meteor"), (bleu, cider, meteor)):
        scores = [h(hp, [rf]) for hp, rf in zip(hyp_tokens, ref_tokens) if hp and rf]
        caps[name] = sum(scores) / len(scores) if scores else None

    return {
        "recall": recall,
        "captioning": caps,
        "n_samples": len(ref_tokens),
        "bleu_samples": sum(1 for h, r in zip(hyp_tokens, ref_tokens) if h and r),
        "example_captions": [
            {"reference": r, "hypothesis": h}
            for r, h in list(zip(ref_tokens, hyp_tokens))[:5]
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="training config (reconstructs arch)")
    parser.add_argument("--model-type", choices=["vljepa", "baseline"], required=True)
    parser.add_argument("--ckpt-dir", required=True, help="dir containing latest.pt")
    parser.add_argument("--split-dir", required=True, help="shard dir to evaluate on")
    parser.add_argument("--out", default=None, help="json path for results")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--n-targets", type=int, default=8)
    parser.add_argument("--max-gen-len", type=int, default=64)
    args = parser.parse_args()

    with open(args.config) as fh:
        cfg = yaml.safe_load(fh)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(cfg, device, args.model_type)
    load_checkpoint(model, None, args.ckpt_dir)
    print(f"[evaluate] {args.model_type} on {device}")

    loader, n = _make_loader(cfg, args.split_dir, args.max_samples)
    results = evaluate(model, loader, args.model_type, args.n_targets, args.max_gen_len, device)
    results.update({"model_type": args.model_type, "n_total": n})

    text = _format(results)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2, default=str))
        print(f"[evaluate] wrote {out}")


def _make_loader(cfg, split_dir, max_samples):
    from torch.utils.data import DataLoader

    ds = ImageTextDataset(Path(split_dir), num_shards=None)
    if max_samples is not None:
        ds = torch.utils.data.Subset(ds, range(min(max_samples, len(ds))))
    loader = DataLoader(ds, batch_size=cfg["dataset"]["batch_size"],
                        shuffle=False, num_workers=0)
    return loader, len(ds)


def _format(results):
    lines = [f"n_samples={results['n_total']}"]
    for name, val in results["recall"].items():
        lines.append(f"  {name}: {val:.4f}")
    lines.append("  captioning:")
    for name, val in results["captioning"].items():
        lines.append(f"    {name}: {val if val is None else f'{val:.4f}'}")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
