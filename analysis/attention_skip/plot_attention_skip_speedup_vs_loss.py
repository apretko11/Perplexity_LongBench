#!/usr/bin/env python3
"""Plot evaluation speedup versus absolute loss degradation.

Uses existing attention-skipping evaluation results.
Does not rerun evaluations or modify existing figures.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from plot_attention_skip_normalized_depth_and_speedup import (
    MODEL_SIZES,
    DROPOUTS,
    NUM_LAYERS,
    PRACTICAL_LIMIT,
    AD_COLORS,
    AD_MARKERS,
    load_results,
    setup_fonts,
)


def load_losses(results_dir, data):
    """Read and validate the original token-level mean NLL."""

    lookup = {
        (m.model, m.skipped): key
        for key, m in data.items()
    }

    losses = {}

    for path in sorted(results_dir.glob("skip*/summary.csv")):
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):

                key = lookup[
                    (row["model"], int(row["num_skipped"]))
                ]

                loss = float(row["avg_nll"])
                nll_sum = float(row["nll_sum"])
                tokens = int(row["scored_tokens"])

                if key in losses:
                    raise RuntimeError(f"Duplicate loss: {key}")

                if not math.isfinite(loss) or loss < 0 or tokens <= 0:
                    raise RuntimeError(f"Invalid loss: {key}")

                if not math.isclose(
                    loss, nll_sum / tokens,
                    rel_tol=1e-6, abs_tol=1e-8,
                ):
                    raise RuntimeError(f"NLL mismatch: {key}")

                if not math.isclose(
                    loss, math.log(data[key].ppl),
                    rel_tol=1e-6, abs_tol=1e-8,
                ):
                    raise RuntimeError(f"PPL/NLL mismatch: {key}")

                losses[key] = loss

    if set(losses) != set(data):
        raise RuntimeError("Loss measurements do not match results")

    print(f"PASS: validated all {len(losses)} NLL measurements")

    return losses


def build_series(data, losses):

    series = {}

    for size in MODEL_SIZES:

        # Common quality baseline within each model family.
        loss_baseline = losses[(size, 0.0, 0)]

        for ad in DROPOUTS:

            # Timing baseline for the same model checkpoint.
            time_baseline = data[(size, ad, 0)].evaluation_seconds

            points = []

            for k in range(NUM_LAYERS[size] + 1):

                key = (size, ad, k)

                points.append({
                    "skipped": k,
                    "loss_degradation": (
                        losses[key] - loss_baseline
                    ),
                    "evaluation_speedup": (
                        time_baseline
                        / data[key].evaluation_seconds
                    ),
                })

            series[(size, ad)] = points

    return series


def padded_limits(values, reference, min_padding=0.01):
    """Data-driven axis limits including the reference value."""

    low = min(min(values), reference)
    high = max(max(values), reference)

    padding = max(
        0.06 * (high - low),
        min_padding,
    )

    return low - padding, high + padding


def plot_speedup_vs_loss(series, outdir):

    setup_fonts()

    fig, axes = plt.subplots(
        2, 3,
        figsize=(17.7, 10.0),
        sharey="row",
    )

    for row_idx, practical_only in enumerate((False, True)):

        # Common speedup limits across each row.
        row_speedups = [
            p["evaluation_speedup"]
            for (size, ad), pts in series.items()
            for p in pts
            if not practical_only
            or p["skipped"] <= PRACTICAL_LIMIT[size]
        ]

        ymin, ymax = padded_limits(row_speedups, 1.0)

        for col, size in enumerate(MODEL_SIZES):

            ax = axes[row_idx, col]
            panel_losses = []

            for ad in DROPOUTS:

                pts = series[(size, ad)]

                if practical_only:
                    pts = [
                        p for p in pts
                        if p["skipped"] <= PRACTICAL_LIMIT[size]
                    ]

                xs = [p["loss_degradation"] for p in pts]
                ys = [p["evaluation_speedup"] for p in pts]

                panel_losses.extend(xs)

                ax.plot(
                    xs,
                    ys,
                    color=AD_COLORS[ad],
                    marker=AD_MARKERS[ad],
                    markersize=4.0,
                    lw=1.65,
                    label=f"AD {ad:.1f}",
                )

            # Linear, data-driven axes.
            xmin, xmax = padded_limits(panel_losses, 0.0)

            ax.set_xlim(xmin, xmax)
            ax.set_ylim(ymin, ymax)

            ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

            ax.axvline(
                0.0, color="0.6", ls="--", lw=0.9,
            )

            ax.axhline(
                1.0, color="0.6", ls=":", lw=0.8,
            )

            ax.grid(
                True,
                which="major",
                linewidth=0.75,
            )

            if practical_only:
                ax.set_title(
                    f"Celerity {size}M — practical: "
                    f"0–{PRACTICAL_LIMIT[size]} skipped"
                )
            else:
                ax.set_title(
                    f"Celerity {size}M — full: "
                    f"0–{NUM_LAYERS[size]} skipped"
                )

            if row_idx == 1:
                ax.set_xlabel(
                    "Loss degradation (ΔNLL, nats/token)"
                )

        axes[row_idx, 0].set_ylabel(
            "Evaluation speedup (×)"
        )

    fig.suptitle(
        "Evaluation Speedup vs. Loss Degradation",
        fontsize=20,
        fontweight="bold",
        y=0.986,
    )

    fig.text(
        0.5,
        0.950,
        "Loss relative to AD = 0.0, skip = 0 "
        "(within each model size); "
        "speedup relative to the same checkpoint without skipping",
        ha="center",
        fontsize=11,
    )

    fig.text(
        0.5,
        0.026,
        "Evaluation wall-clock only; model loading excluded. "
        "All runs: 240 LongBench examples, best-reference, 8K context.",
        ha="center",
        fontsize=9.5,
        color="0.3",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.049),
        ncol=4,
        frameon=True,
    )

    fig.subplots_adjust(
        top=0.875,
        bottom=0.155,
        left=0.075,
        right=0.985,
        hspace=0.36,
        wspace=0.16,
    )

    outdir.mkdir(parents=True, exist_ok=True)

    path = outdir / "attention_skip_speedup_vs_loss.png"

    fig.savefig(
        path,
        dpi=220,
        facecolor="white",
        bbox_inches="tight",
    )

    plt.close(fig)

    print(f"Saved {path}")


def main():

    repo_root = Path(__file__).resolve().parents[2]

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=repo_root / "results" / "attention_skip_8k_20tpp",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=repo_root / "reports" / "attention_skip_8k_20tpp",
    )

    args = parser.parse_args()

    data = load_results(args.results_dir)
    losses = load_losses(args.results_dir, data)
    series = build_series(data, losses)

    plot_speedup_vs_loss(series, args.output_dir)

    print("PASS: loss degradation figure generated")
    print("Existing results and figures were not modified.")


if __name__ == "__main__":
    main()
