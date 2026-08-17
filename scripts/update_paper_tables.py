"""Fill the paper's results tables (Table I + design-space table) from results/.

Reads results/paper_results.json (produced by run_all.py / collect_results.py) and
rewrites the TBD placeholders in paper/main.tex.

Safety: refuses to modify the paper unless the results come from the real
Flickr30k run (dataset == "flickr30k" with both model evals present), so local
synthetic/validation numbers never leak into the manuscript.

Usage (after the real Colab run):
    python scripts/update_paper_tables.py --paper paper/main.tex
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_results():
    path = ROOT / "results" / "paper_results.json"
    if not path.exists():
        return None
    return json.load(open(path))


def parse_trainable(efficiency_txt):
    """results/efficiency_table.txt -> {'vljepa': params, 'baseline': params}."""
    params = {}
    for line in efficiency_txt.splitlines():
        m = re.search(r"(VL-JEPA|token-space baseline)\s+\(params total=.*?\s+trainable=([\d,]+)", line)
        if m:
            params["vljepa" if m.group(1) == "VL-JEPA" else "baseline"] = m.group(2)
    return params


def fmt_pct(x):
    return f"{x:.2f}" if isinstance(x, float) else str(x)


def fmt_params(s):
    if s is None:
        return "TBD"
    try:
        return f"{int(s.replace(',', '')) / 1e6:.1f}M"
    except (ValueError, AttributeError):
        return "TBD"


def build_ablation_table(ablation_axes):
    """Generate a LaTeX table for the design-space analysis."""
    if not ablation_axes:
        return None
    rows = []
    for axis, entries in ablation_axes.items():
        labels = {"n_targets": "Targets $N$", "ema": "EMA $m$",
                  "lcd": "LCD end $p$", "pred_depth": "Predictor depth"}
        label = labels.get(axis, axis)
        for e in entries:
            fl = e.get("final_loss")
            rows.append(f"{label} & {e['value']} & "
                        f"{fl:.4f}" if fl is not None else f"{label} & {e['value']} & TBD")
    body = " \\\\\n".join(rows)
    return (
        "\\begin{table}[htbp]\n"
        "\\centering\n"
        "\\caption{Design-space analysis (Flickr30k, one factor changed at a "
        "time, final validation loss).}\n"
        "\\label{tab:ablation}\n"
        "\\begin{tabular}{lcc}\n"
        "\\hline\n"
        "\\bfseries Factor & \\bfseries Value & \\bfseries Final loss \\\\\n"
        "\\hline\n"
        f"{body} \\\\\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper", type=Path, default=ROOT / "paper" / "main.tex")
    parser.add_argument("--force", action="store_true",
                        help="update even without real flickr30k results (for dev)")
    args = parser.parse_args()

    results = load_results()
    if results is None:
        print("[update_paper_tables] results/paper_results.json not found - nothing to do")
        return
    if results.get("synthetic") or results.get("dataset") != "flickr30k" or len(results.get("runs", {})) < 2:
        reason = ("results are synthetic-validation data" if results.get("synthetic")
                  else f"dataset is '{results.get('dataset')}' (want 'flickr30k')")
        if not args.force:
            print(f"[update_paper_tables] refusing: {reason}. Run scripts/run_all.py "
                  "on a Colab T4 for real Flickr30k results, or pass --force.")
            return
        print("[update_paper_tables] WARNING: updating with non-flickr30k results (--force)")

    tex = args.paper.read_text(encoding="utf-8")

    eff = ROOT / "results" / "efficiency_table.txt"
    trainable = parse_trainable(eff.read_text()) if eff.exists() else {}

    recall = {k: v.get("recall", {}) for k, v in results["runs"].items()}

    def fill_row(pattern, kind):
        nonlocal tex
        m = re.search(pattern, tex)
        if not m:
            print(f"[update_paper_tables] row not found: {kind}")
            return
        i2t = recall.get(kind, {}).get("i2t_r@5")
        t2i = recall.get(kind, {}).get("t2i_r@5")
        params = trainable.get(kind)
        repl = f"{fmt_params(params)} & {fmt_pct(i2t)} & {fmt_pct(t2i)} \\\\"
        tex = tex[: m.start()] + m.group(1) + repl + tex[m.end():]

    fill_row(r"(VL-JEPA \(ours, \$N\{=\}8\$\)[^\n]*& )TBD & TBD & TBD \\\\", "vljepa")
    fill_row(r"(Token-space baseline[^\n]*& )TBD & TBD & TBD \\\\", "baseline")

    ablation_table = build_ablation_table(results.get("ablation_axes", {}))
    if ablation_table:
        anchor = "\\section{Reproducibility Notes}"
        if anchor in tex and "\\label{tab:ablation}" not in tex:
            tex = tex.replace(anchor, ablation_table + "\n" + anchor, 1)

    args.paper.write_text(tex, encoding="utf-8")
    print(f"[update_paper_tables] updated {args.paper}")


if __name__ == "__main__":
    main()
