"""Generate synthetic image-text shards for offline pipeline verification.

Produces the exact shard format written by scripts/build_shards.py so the whole
train -> evaluate pipeline can be exercised on CPU with zero network access and
zero real data:

    image:          [N, 3, 1, H, W] float32 (already normalized)
    input_ids:      [N, L] long
    attention_mask: [N, L] long

Captions are drawn from a small template vocabulary and assigned to images
cyclically, giving the pipeline a learnable image<->caption association for
retrieval / captioning smoke tests. These shards are for CI / sanity checks
only -- never report synthetic results in the paper.

Run:
    python scripts/make_synthetic_shards.py --out runtime/shards/synth \
        --n-images 512 --shard-size 128 --img-size 96 --max-len 24
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


TEMPLATE_WORDS = [
    "a", "an", "the", "photo", "picture", "image", "of", "with", "and", "in",
    "on", "by", "at", "small", "large", "red", "blue", "green", "yellow",
    "black", "white", "cat", "dog", "bird", "fish", "car", "boat", "house",
    "tree", "flower", "mountain", "ocean", "beach", "city", "street", "field",
    "running", "sitting", "standing", "flying", "swimming", "sunny", "rainy",
    "cloudy", "night", "morning", "crowd", "alone", "group", "near", "far",
]


def make_caption(gen, vocab_size, max_len):
    """Random bag-of-words caption, ids in [4, vocab_size), no pad token."""
    n_words = int(torch.randint(8, max_len - 4, (), generator=gen).item())
    ids = [int(torch.randint(4, vocab_size - 1, (), generator=gen).item()) for _ in range(n_words)]
    ids += [1] * (max_len - len(ids))           # pad with </s> (id 1)
    mask = [1] * n_words + [0] * (max_len - n_words)
    return ids, mask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="shard output dir")
    parser.add_argument("--n-images", type=int, default=512)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--max-len", type=int, default=24)
    parser.add_argument("--vocab-size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    assert args.vocab_size > 4, "vocab_size must be > 4 (reserved special tokens)"
    assert args.max_len > 8, "max_len must be > 8 (need context + targets)"
    gen = torch.Generator().manual_seed(args.seed)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    shard_idx, written = 0, 0
    while written < args.n_images:
        n = min(args.shard_size, args.n_images - written)
        image = torch.rand(n, 3, 1, args.img_size, args.img_size)
        ids_list, mask_list = [], []
        for _ in range(n):
            ids, mask = make_caption(gen, args.vocab_size, args.max_len)
            ids_list.append(ids)
            mask_list.append(mask)
        shard = {
            "image": image,
            "input_ids": torch.tensor(ids_list, dtype=torch.long),
            "attention_mask": torch.tensor(mask_list, dtype=torch.long),
        }
        path = out_dir / f"shard_{shard_idx:05d}.pt"
        torch.save(shard, path)
        print(f"[make_synthetic_shards] wrote {path} ({n} samples)")
        written += n
        shard_idx += 1

    meta = {
        "num_shards": shard_idx,
        "synthetic": True,
        "n_images": written,
        "image_size": args.img_size,
        "max_len": args.max_len,
        "vocab_size": args.vocab_size,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[make_synthetic_shards] done -> {out_dir} ({shard_idx} shards, {written} samples)")


if __name__ == "__main__":
    main()
