"""One-command orchestrator for the full paper pipeline (Colab).

Runs, in order, every stage of the VL-JEPA@Scale-Down experiment so a single
invocation produces the paper's result artifacts:

    1. data      build shards (train + test) if missing
    2. train     VL-JEPA (resume-safe) + token-space baseline
    3. evaluate  retrieval + captioning for both models -> results/<dataset>_eval_*.json
    4. ablate    design-space axes (N, EMA momentum, LCD, predictor depth)
    5. collect   aggregate everything -> results/paper_results.json + paper_results.md

Every stage skips gracefully when its artifacts already exist (or with the
--skip-* flags), and training resumes from its own checkpoints, so Colab
disconnects are survivable.

Real paper run (T4 / 16GB, Flickr30k on Drive):
    python scripts/run_all.py --dataset flickr30k --base-dir /content/drive/MyDrive/vljepa

Local CPU validation (real images, tiny budget):
    python scripts/run_all.py --dataset cifar100 --steps 24 --batch 8 \
        --img-size 96 --train-images 320 --test-images 80 --shard-size 64
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

BASE_VLJEPA = ROOT / "configs" / "train_vljepa_small.yaml"
BASE_BASELINE = ROOT / "configs" / "train_baseline.yaml"

# ablation axis -> {label: {config path: value}}; change one factor at a time
ABLATIONS = {
    "n_targets": {1: {"train.n_targets": 1}, 4: {"train.n_targets": 4},
                  8: {"train.n_targets": 8}},
    "ema": {99: {"train.ema_momentum": 0.99}, 996: {"train.ema_momentum": 0.996},
            999: {"train.ema_momentum": 0.999}},
    "lcd": {0: {"train.mask_drop_begin": 0.0, "train.mask_drop_end": 0.0},
            25: {"train.mask_drop_begin": 0.0, "train.mask_drop_end": 0.25},
            50: {"train.mask_drop_begin": 0.0, "train.mask_drop_end": 0.5}},
    "pred_depth": {3: {"model.predictor_depth": 3},
                   6: {"model.predictor_depth": 6},
                   12: {"model.predictor_depth": 12}},
}


def sh(cmd):
    print(f"\n>>> {cmd}")
    subprocess.run(cmd, cwd=ROOT, check=True)


def set_path(cfg, dotted_key, value):
    sec, key = dotted_key.split(".")
    if sec not in cfg:
        cfg[sec] = {}
    cfg[sec][key] = value


def make_config(base, overrides, out_path):
    cfg = copy.deepcopy(base)
    for k, v in overrides.items():
        set_path(cfg, k, v)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_path, "w"))
    return cfg


def build_data(args):
    if args.data_builder == "hf":
        sh(["python", "scripts/build_shards.py", "--dataset", args.dataset,
            "--out", str(args.train_dir), "--max-images", str(args.train_images),
            "--shard-size", str(args.shard_size), "--max-len", str(args.max_len),
            "--image-size", str(args.img_size)])
        sh(["python", "scripts/build_shards.py", "--dataset", args.dataset,
            "--out", str(args.test_dir), "--max-images", str(args.test_images),
            "--shard-size", str(args.shard_size), "--max-len", str(args.max_len),
            "--image-size", str(args.img_size),
            "--filter-field", "split", "--filter-value", "test"])
    else:
        for split, out_dir, n in (("train", args.train_dir, args.train_images),
                                  ("test", args.test_dir, args.test_images)):
            sh(["python", "scripts/build_shards_class.py", "--dataset", args.dataset,
                "--split", split, "--out", str(out_dir), "--max-images", str(n),
                "--shard-size", str(args.shard_size), "--img-size", str(args.img_size),
                "--max-len", str(args.max_len)])


def setup_synthetic(args):
    """Fast end-to-end validation on existing 96px synthetic shards."""
    import shutil
    synth_shard = ROOT / "runtime" / "shards" / "synth"
    for name in ("synth_train", "synth_test"):
        d = args.base_dir / "shards" / name
        if not d.exists() or not list(d.glob("*.pt")):
            shutil.copytree(synth_shard, d, dirs_exist_ok=True)
    args.train_dir = args.base_dir / "shards" / "synth_train"
    args.test_dir = args.base_dir / "shards" / "synth_test"
    args.img_size = 96
    args.random_tower = True
    return args


def train_one(kind, args):
    tag = f"{args.dataset}_{kind}"
    ckpt_dir = args.base_dir / f"ckpt_{tag}"
    overrides = {
        "dataset.shard_dir": str(args.train_dir),
        "dataset.batch_size": args.batch,
        "dataset.num_workers": args.workers,
        "vision.img_size": args.img_size,
        "train.ckpt_dir": str(ckpt_dir),
        "train.max_steps": args.steps,
        "train.warmup_steps": args.warmup,
        "train.log_every": args.log_every,
        "train.ckpt_every": args.ckpt_every,
    }
    if args.random_tower:
        overrides["vision.pretrained"] = False
    base = yaml.safe_load(open(BASE_VLJEPA if kind == "vljepa" else BASE_BASELINE))
    make_config(base, overrides, args.base_dir / f"{tag}.yaml")
    script = "vljepa/train.py" if kind == "vljepa" else "vljepa/train_baseline.py"
    sh(["python", script, "--config", str(args.base_dir / f"{tag}.yaml")])
    return ckpt_dir


def evaluate(kind, args, ckpt_dir):
    out = ROOT / "results" / f"{args.dataset}_eval_{kind}.json"
    sh(["python", "scripts/evaluate.py", "--config",
        str(args.base_dir / f"{args.dataset}_{kind}.yaml"), "--model-type",
        kind, "--ckpt-dir", str(ckpt_dir), "--split-dir", str(args.test_dir),
        "--out", str(out), "--n-targets", str(args.n_targets),
        "--max-samples", str(args.eval_samples)])
    return out


def run_ablations(args):
    base = yaml.safe_load(open(BASE_VLJEPA))
    rows, losses = [], {}
    abl_warmup = max(2, args.ablation_steps // 8)
    for axis in args.ablations:
        for label, overrides in ABLATIONS[axis].items():
            name = f"{axis}_{label}"
            ckpt_dir = args.base_dir / f"abl_ckpt_{args.dataset}_{name}"
            overrides = dict(overrides)
            if args.random_tower:
                overrides["vision.pretrained"] = False
            overrides.update({
                "dataset.shard_dir": str(args.train_dir),
                "dataset.batch_size": args.batch,
                "dataset.num_workers": args.workers,
                "vision.img_size": args.img_size,
                "train.ckpt_dir": str(ckpt_dir),
                "train.max_steps": args.ablation_steps,
                "train.warmup_steps": abl_warmup,
                "train.log_every": max(1, args.ablation_steps // 4),
                "train.ckpt_every": max(1, args.ablation_steps // 2),
            })
            make_config(base, overrides, args.base_dir / f"abl_{args.dataset}_{name}.yaml")
            sh(["python", "vljepa/train.py", "--config",
                str(args.base_dir / f"abl_{args.dataset}_{name}.yaml")])
            log = ckpt_dir / "train_log.csv"
            if log.exists():
                vals = [float(line.split(",")[2]) for line in
                        log.read_text().splitlines()[1:] if line.strip()]
                rows.append({"ablation": name, "final_loss": vals[-1] if vals else None,
                             "min_loss": min(vals) if vals else None})
                losses[f"abl_{name}"] = vals[-1] if vals else None
    return rows


def collect(args, eval_paths, ablation_rows):
    results = {
        "dataset": args.dataset,
        "img_size": args.img_size,
        "steps": args.steps,
        "batch": args.batch,
        "config": str(BASE_VLJEPA),
        "runs": {},
    }
    for kind, path in eval_paths.items():
        if path.exists():
            results["runs"][kind] = json.load(open(path))
    if ablation_rows:
        results["ablations"] = ablation_rows

    out = ROOT / "results" / "paper_results.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))

    lines = [f"# Paper results ({args.dataset})",
             f"dataset={args.dataset} img_size={args.img_size} steps={args.steps} "
             f"batch={args.batch}",
             "", "| model | i2t R@1 | i2t R@5 | i2t R@10 | t2i R@1 | t2i R@5 | t2i R@10 |"]
    for kind, path in eval_paths.items():
        if not path.exists():
            continue
        r = json.load(open(path)).get("recall", {})
        lines.append(f"| {kind} | {r.get('i2t_r@1', 'n/a')} | {r.get('i2t_r@5', 'n/a')} "
                     f"| {r.get('i2t_r@10', 'n/a')} | {r.get('t2i_r@1', 'n/a')} "
                     f"| {r.get('t2i_r@5', 'n/a')} | {r.get('t2i_r@10', 'n/a')} |")
    for row in ablation_rows:
        lines.append(f"ablation {row['ablation']}: final_loss={row['final_loss']}")
    md = ROOT / "results" / "paper_results.md"
    md.write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", choices=["flickr30k", "cifar100", "cifar10"],
                   default="flickr30k")
    p.add_argument("--data-builder", choices=["hf", "class"], default=None,
                   help="hf = HF dataset (flickr30k), class = torchvision class names")
    p.add_argument("--base-dir", type=Path, default=Path("runtime"),
                   help="shards/ckpts live here; point at Drive on Colab")
    p.add_argument("--train-images", type=int, default=15000)
    p.add_argument("--test-images", type=int, default=2000)
    p.add_argument("--shard-size", type=int, default=256)
    p.add_argument("--max-len", type=int, default=64)
    p.add_argument("--img-size", type=int, default=384)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--ablation-steps", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--ckpt-every", type=int, default=500)
    p.add_argument("--n-targets", type=int, default=8)
    p.add_argument("--eval-samples", type=int, default=None)
    p.add_argument("--random-tower", action="store_true",
                   help="random-init vision tower (fast local CPU validation only)")
    p.add_argument("--synthetic", action="store_true",
                   help="skip data download; use existing runtime/shards/synth for fast validation")
    p.add_argument("--ablations", nargs="*", choices=list(ABLATIONS),
                   default=list(ABLATIONS))
    p.add_argument("--no-ablations", action="store_true")
    for flag in ("data", "train-vljepa", "train-baseline", "eval", "ablation"):
        p.add_argument(f"--skip-{flag}", action="store_true")
    args = p.parse_args()

    if args.data_builder is None:
        args.data_builder = "hf" if args.dataset == "flickr30k" else "class"
    args.base_dir = args.base_dir.resolve()
    args.train_dir = args.base_dir / "shards" / f"{args.dataset}_train"
    args.test_dir = args.base_dir / "shards" / f"{args.dataset}_test"
    args.base_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results").mkdir(exist_ok=True)

    if args.synthetic:
        args = setup_synthetic(args)
        print(f"[run_all] synthetic mode: img_size={args.img_size}, random_tower=True")

    if not args.skip_data and (not list(args.train_dir.glob("*.pt"))
                               or not list(args.test_dir.glob("*.pt"))):
        build_data(args)
    else:
        print("[run_all] data stage skipped")

    ckpts = {}
    if not args.skip_train_vljepa:
        ckpts["vljepa"] = train_one("vljepa", args)
    if not args.skip_train_baseline:
        ckpts["baseline"] = train_one("baseline", args)

    eval_paths = {}
    if not args.skip_eval:
        for kind, ckpt_dir in ckpts.items():
            if (ckpt_dir / "latest.pt").exists():
                eval_paths[kind] = evaluate(kind, args, ckpt_dir)
    else:
        for kind in ("vljepa", "baseline"):
            p_ = ROOT / "results" / f"{args.dataset}_eval_{kind}.json"
            if p_.exists():
                eval_paths[kind] = p_

    ablation_rows = []
    if not args.no_ablations and not args.skip_ablation:
        ablation_rows = run_ablations(args)

    collect(args, eval_paths, ablation_rows)


if __name__ == "__main__":
    main()
