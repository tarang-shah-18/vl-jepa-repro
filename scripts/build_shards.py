"""Build Colab-survivable .pt shards from an HF image-text dataset.

One-time preprocessing: V-JEPA 2.1 eval transform (Resize->CenterCrop->Normalize)
plus RoBERTa tokenization, cached as shards so Colab disconnects never re-trigger
downloads or preprocessing.

Examples (Colab):
    python scripts/build_shards.py --dataset flickr30k --out runtime/shards/train \
        --max-images 15000
    python scripts/build_shards.py --dataset flickr30k --out runtime/shards/test \
        --filter-field split --filter-value test
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vljepa.data.vision_encoder import make_image_transform, pil_to_vjepa_tensor

PRESETS = {
    "flickr30k": {
        "hf": "nlphuji/flickr30k",
        "split": "test",
        "image_key": "image",
        "caption_key": "caption",
        "caption_is_list": True,
    },
}

PAD_TOKEN_ID = 1  # roberta-base </s>
BOS_TOKEN_ID = 0  # roberta-base <s>


def tokenize_captions(tokenizer, texts, max_len):
    enc = tokenizer(
        texts,
        truncation=True,
        padding="max_length",
        max_length=max_len,
        return_tensors="pt",
    )
    return enc["input_ids"], enc["attention_mask"]


def process_one(item, image_key, caption_key, caption_is_list, caption_index,
                transform, tokenizer, max_len):
    image = item[image_key]
    cap = item[caption_key]
    if caption_is_list:
        cap = cap[caption_index]
    img_t = pil_to_vjepa_tensor(image, transform)  # [3, 1, H, W] float32
    input_ids, attention_mask = tokenize_captions(tokenizer, [cap], max_len)
    return img_t, input_ids[0], attention_mask[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=sorted(PRESETS), default="flickr30k")
    parser.add_argument("--out", required=True, help="shard output dir")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=256)
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--caption-index", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--filter-field", default=None)
    parser.add_argument("--filter-value", default=None)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import RobertaTokenizerFast

    preset = PRESETS[args.dataset]
    from datasets import load_dataset

    print(f"[build_shards] loading {preset['hf']} (split={preset['split']})")
    ds = load_dataset(preset["hf"], split=preset["split"])
    if args.filter_field:
        ds = ds.filter(lambda ex: ex[args.filter_field] == args.filter_value)
    if args.max_images:
        ds = ds.select(range(min(args.max_images, len(ds))))
    print(f"[build_shards] {len(ds)} rows")

    tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
    transform = make_image_transform(args.image_size)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def run(item):
        return process_one(
            item, preset["image_key"], preset["caption_key"], preset["caption_is_list"],
            args.caption_index, transform, tokenizer, args.max_len,
        )

    images, input_ids, attention_mask = [], [], []
    shard_idx = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(run, ds, chunksize=16)):
            img_t, ids, mask = result
            images.append(img_t)
            input_ids.append(ids)
            attention_mask.append(mask)
            if len(images) >= args.shard_size:
                _flush(out_dir, shard_idx, images, input_ids, attention_mask, args)
                shard_idx += 1
                images, input_ids, attention_mask = [], [], []
            if (i + 1) % 1000 == 0:
                print(f"[build_shards] processed {i + 1}/{len(ds)}")

    if images:
        _flush(out_dir, shard_idx, images, input_ids, attention_mask, args)
    meta = {"num_shards": shard_idx + (1 if images else 0), "dataset": args.dataset,
            "image_size": args.image_size, "max_len": args.max_len}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[build_shards] done -> {out_dir} ({meta['num_shards']} shards)")


def _flush(out_dir, idx, images, input_ids, attention_mask, args):
    path = out_dir / f"shard_{idx:05d}.pt"
    torch.save(
        {
            "image": torch.stack(images),          # [N, 3, 1, H, W] float32 (normalized)
            "input_ids": torch.stack(input_ids),   # [N, L] long
            "attention_mask": torch.stack(attention_mask),  # [N, L] long
        },
        path,
    )
    print(f"[build_shards] wrote {path} ({len(images)} samples)")


if __name__ == "__main__":
    main()
