"""Build .pt shards from a torchvision classification dataset.

Real images (non-gated, no HF auth) with the class name as the caption, so the
full train -> evaluate pipeline can be exercised on real data without a gated
image-text dataset. The produced shard format matches scripts/build_shards.py:

    image:          [N, 3, 1, H, W] float32 (normalized)
    input_ids:      [N, L] long
    attention_mask: [N, L] long

This is a LOCAL VALIDATION / smoke-test data source only -- it is not a paper
dataset. Numbers produced from it must never be reported as Flickr30k results.

Run:
    python scripts/build_shards_class.py --dataset cifar100 --split train \
        --out runtime/shards/cifar100_train --max-images 320 --img-size 96
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vljepa.data.vision_encoder import make_image_transform, pil_to_vjepa_tensor

PAD_TOKEN_ID = 1  # roberta-base </s>


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["cifar100", "cifar10"], default="cifar100")
    parser.add_argument("--split", choices=["train", "test"], default="train")
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=128)
    parser.add_argument("--img-size", type=int, default=96)
    parser.add_argument("--max-len", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default=str(
        Path("C:/Users/Chavan/AppData/Local/Temp/opencode/tv_data")))
    args = parser.parse_args()

    import torchvision.transforms as T
    import torchvision.datasets as D

    from transformers import RobertaTokenizerFast

    ds_cls = getattr(D, args.dataset.upper())
    ds = ds_cls(root=args.data_root, split=args.split, download=True,
                transform=T.Identity())
    if args.max_images:
        ds = torch.utils.data.Subset(ds, range(min(args.max_images, len(ds))))
    classes = ds_cls(root=args.data_root, split="train", download=True).classes
    print(f"[build_shards_class] {args.dataset}/{args.split}: {len(ds)} rows, "
          f"{len(classes)} classes")

    tokenizer = RobertaTokenizerFast.from_pretrained("roberta-base")
    transform = make_image_transform(args.img_size)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    images, input_ids, attention_mask = [], [], []
    shard_idx = 0
    for i, (pil_img, label) in enumerate(ds):
        cap = classes[int(label)]
        img_t = pil_to_vjepa_tensor(pil_img, transform)  # [3, 1, H, W]
        enc = tokenizer(cap, truncation=True, padding="max_length",
                        max_length=args.max_len, return_tensors="pt")
        images.append(img_t)
        input_ids.append(enc["input_ids"][0])
        attention_mask.append(enc["attention_mask"][0])
        if len(images) >= args.shard_size:
            _flush(out_dir, shard_idx, images, input_ids, attention_mask, args)
            shard_idx += 1
            images, input_ids, attention_mask = [], [], []
        if (i + 1) % 200 == 0:
            print(f"[build_shards_class] processed {i + 1}/{len(ds)}")

    if images:
        _flush(out_dir, shard_idx, images, input_ids, attention_mask, args)
    meta = {"num_shards": shard_idx + (1 if images else 0), "dataset": args.dataset,
            "split": args.split, "image_size": args.img_size, "max_len": args.max_len,
            "classes": classes}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"[build_shards_class] done -> {out_dir}")


def _flush(out_dir, idx, images, input_ids, attention_mask, args):
    path = out_dir / f"shard_{idx:05d}.pt"
    torch.save(
        {
            "image": torch.stack(images),
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
        },
        path,
    )
    print(f"[build_shards_class] wrote {path} ({len(images)} samples)")


if __name__ == "__main__":
    main()
