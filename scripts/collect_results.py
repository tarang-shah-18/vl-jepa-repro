"""Aggregate evaluation + ablation results into paper-ready JSON and markdown.

Called by run_all.py --collect, or standalone:
    python scripts/collect_results.py --dataset flickr30k
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ABLATION_AXES = {
    "n_targets": [1, 4, 8],
    "ema": [99, 996, 999],
    "lcd": [0, 25, 50],
    "pred_depth": [3, 6, 12],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--base-dir", type=Path, default=ROOT / "runtime")
    parser.add_argument("--train-dir", type=Path, default=None,
                        help="train shard dir (default <base-dir>/shards/<dataset>_train)")
    parser.add_argument("--ablation-axes", nargs="*", default=list(ABLATION_AXES))
    args = parser.parse_args()

    results = {"dataset": args.dataset, "runs": {}, "ablations": [], "ablation_axes": {}}

    meta_path = args.train_dir or args.base_dir / "shards" / f"{args.dataset}_train"
    meta_path = meta_path / "meta.json"
    if meta_path.exists():
        meta = json.load(open(meta_path))
        if meta.get("synthetic"):
            results["dataset"] = f"{args.dataset} (synthetic)"
            results["synthetic"] = True
            results["note"] = ("LOCAL SYNTHETIC VALIDATION - not paper results. "
                               "Run scripts/run_all.py on a Colab T4 for real numbers.")

    for kind in ("vljepa", "baseline"):
        path = ROOT / "results" / f"{args.dataset}_eval_{kind}.json"
        if path.exists():
            results["runs"][kind] = json.load(open(path))

    for axis in args.ablation_axes:
        for label in ABLATION_AXES.get(axis, []):
            name = f"{axis}_{label}"
            log = args.base_dir / f"abl_ckpt_{args.dataset}_{name}" / "train_log.csv"
            if log.exists():
                vals = [float(line.split(",")[2]) for line in
                        log.read_text().splitlines()[1:] if line.strip()]
                row = {"name": name, "axis": axis, "value": label,
                       "final_loss": vals[-1] if vals else None,
                       "min_loss": min(vals) if vals else None,
                       "loss_curve": vals}
                results["ablations"].append(row)
                results["ablation_axes"].setdefault(axis, []).append(row)

    out = ROOT / "results" / "paper_results.json"
    out.write_text(json.dumps(results, indent=2, default=str))

    lines = [f"# Results: {args.dataset}", ""]
    for kind, data in results["runs"].items():
        r = data.get("recall", {})
        lines.append(f"## {kind}")
        for k, v in r.items():
            lines.append(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")
        lines.append("")
    if results["ablations"]:
        lines.append("## Ablations")
        for axis, rows in results["ablation_axes"].items():
            lines.append(f"### {axis}")
            for row in rows:
                lines.append(f"  {row['name']}: final_loss={row['final_loss']:.4f}" if row["final_loss"] else
                             f"  {row['name']}: no data")
            lines.append("")

    md = ROOT / "results" / "paper_results.md"
    md.write_text("\n".join(lines))
    print(f"[collect_results] wrote {out} and {md}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
