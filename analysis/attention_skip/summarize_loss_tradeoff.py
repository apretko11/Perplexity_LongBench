#!/usr/bin/env python3
"""Quantify loss degradation and speedup at practical skipping limits."""

import csv
from pathlib import Path

from plot_attention_skip_speedup_vs_loss import (
    load_results,
    load_losses,
    build_series,
    MODEL_SIZES,
    NUM_LAYERS,
    PRACTICAL_LIMIT,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/attention_skip_8k_20tpp"
REPORTS = ROOT / "reports/attention_skip_8k_20tpp"

data = load_results(RESULTS)
losses = load_losses(RESULTS, data)
series = build_series(data, losses)

rows = []

for size in MODEL_SIZES:
    k = PRACTICAL_LIMIT[size]
    n = NUM_LAYERS[size]

    base_loss = losses[(size, 0.0, 0)]

    baseline = series[(size, 0.0)][k]
    dropout = series[(size, 0.8)][k]

    loss0 = baseline["loss_degradation"]
    loss8 = dropout["loss_degradation"]

    assert base_loss > 0
    assert loss0 > 0

    rows.append({
        "model": f"{size}M",
        "layers_skipped": k,
        "total_layers": n,
        "layers_skipped_percent": 100 * k / n,
        "baseline_loss": base_loss,
        "ad0_speedup": baseline["evaluation_speedup"],
        "ild08_speedup": dropout["evaluation_speedup"],
        "ad0_loss_increase": loss0,
        "ild08_loss_increase": loss8,
        "ad0_loss_increase_percent": 100 * loss0 / base_loss,
        "ild08_loss_increase_percent": 100 * loss8 / base_loss,
        "loss_degradation_reduction_percent": 100 * (1 - loss8 / loss0),
    })

REPORTS.mkdir(parents=True, exist_ok=True)

csv_path = REPORTS / "attention_skip_loss_tradeoff.csv"

with csv_path.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

lines = [
    "# Evaluation Speedup and Loss Degradation",
    "",
    "Comparison at approximately 50% of attention layers skipped.",
    "",
    "| Model | Layers skipped | Baseline loss | AD=0.0 speedup | ILD=0.8 speedup | AD=0.0 loss increase | ILD=0.8 loss increase | AD=0.0 loss increase (%) | ILD=0.8 loss increase (%) | Reduction in loss degradation |",
    "|---|" + "---:|" * 9,
]

for r in rows:
    lines.append(
        f"| {r['model']} "
        f"| {r['layers_skipped']}/{r['total_layers']} "
        f"({r['layers_skipped_percent']:.1f}%) "
        f"| {r['baseline_loss']:.4f} "
        f"| {r['ad0_speedup']:.3f}x "
        f"| {r['ild08_speedup']:.3f}x "
        f"| {r['ad0_loss_increase']:.4f} "
        f"| {r['ild08_loss_increase']:.4f} "
        f"| {r['ad0_loss_increase_percent']:.2f}% "
        f"| {r['ild08_loss_increase_percent']:.2f}% "
        f"| {r['loss_degradation_reduction_percent']:.2f}% |"
    )

lines.extend([
    "",
    "## Methodology",
    "",
    "- Baseline loss: AD=0.0 with zero attention layers skipped.",
    "- Loss is mean negative log-likelihood in nats/token.",
    "- Loss increases are relative to the common baseline within each model size.",
    "- Speedup is relative to the same checkpoint without attention skipping.",
    "- Evaluation wall-clock time excludes model loading.",
    "- All evaluations use 240 LongBench examples, best-reference policy, and 8K context.",
    "- Nonzero dropout rates represent linear ILD endpoints.",
    "",
])

md_path = REPORTS / "attention_skip_loss_tradeoff.md"
md_path.write_text("\n".join(lines))

print("\n".join(lines))
print(f"Saved: {csv_path}")
print(f"Saved: {md_path}")
