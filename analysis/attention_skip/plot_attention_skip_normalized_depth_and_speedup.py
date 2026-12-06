#!/usr/bin/env python3
"""Generate the two remaining Celerity attention-layer-skipping figures.

Run from the Perplexity_LongBench repository root:

    python analysis/plot_attention_skip_remaining.py

Reads:  results/attention_skip_8k_20tpp/skipNNN/summary.csv
Writes: reports/attention_skip_8k_20tpp/
        attention_skip_relative_percentage_layers.{png,pdf}
        attention_skip_speedup_vs_ppl.{png,pdf}

Requires: matplotlib, numpy (both already used by the plotting workflow).
This script does not modify existing results, figures, or CSV files.
"""
from __future__ import annotations

import argparse
import csv
import math
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

MODEL_RE = re.compile(r"celerity-(271|504|906)m-8k-ad0p([0248])(?:-ild)?$")
MODEL_SIZES = (271, 504, 906)
DROPOUTS = (0.0, 0.2, 0.4, 0.8)
NUM_LAYERS = {271: 13, 504: 17, 906: 23}
PRACTICAL_LIMIT = {271: 7, 504: 9, 906: 12}
AD_COLORS = {0.0: "#555555", 0.2: "#0077B6", 0.4: "#009B77", 0.8: "#D46A00"}
AD_MARKERS = {0.0: "o", 0.2: "s", 0.4: "^", 0.8: "D"}
SIZE_COLORS = {271: "#555555", 504: "#0077B6", 906: "#009B77"}
SIZE_MARKERS = {271: "o", 504: "s", 906: "^"}


@dataclass(frozen=True)
class Measurement:
    size: int
    dropout: float
    skipped: int
    ppl: float
    evaluation_seconds: float
    num_layers: int
    model: str
    model_revision: str


def load_results(results_dir: Path) -> dict[tuple[int, float, int], Measurement]:
    paths = sorted(results_dir.glob("skip*/summary.csv"))
    if len(paths) != 24:
        raise RuntimeError(f"Expected exactly 24 skip*/summary.csv files; found {len(paths)} in {results_dir}")
    data: dict[tuple[int, float, int], Measurement] = {}
    model_revisions = {}
    settings = set()
    for path in paths:
        folder_match = re.fullmatch(r"skip(\d{3})", path.parent.name)
        if not folder_match:
            raise RuntimeError(f"Unexpected results directory: {path.parent.name}")
        folder_k = int(folder_match.group(1))
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["status"] != "ok":
                    raise RuntimeError(f"Non-OK evaluation in {path}: {row['model']}, {row['status']}")
                match = MODEL_RE.search(row["model"])
                if not match:
                    raise RuntimeError(f"Unexpected model: {row['model']}")
                size, ad_digit = map(int, match.groups())
                dropout = ad_digit / 10.0
                k = int(row["num_skipped"])
                n = int(row["num_layers"])
                if k != folder_k or n != NUM_LAYERS[size] or k > n:
                    raise RuntimeError(f"Skip/layer mismatch for {row['model']} in {path}")
                if int(row["example_count"]) != 240:
                    raise RuntimeError(f"Unexpected example count in {path}: {row['model']}")
                if row["reference_policy"] != "best" or int(row["evaluation_context_tokens"]) != 8192:
                    raise RuntimeError(f"Unexpected eval settings in {path}: {row['model']}")
                settings.add((row["scorer"], row["tokenizer_digest"]))
                model = row["model"]
                rev = row["model_revision"]
                if model in model_revisions and model_revisions[model] != rev:
                    raise RuntimeError(f"Checkpoint revision changed between runs: {model}")
                model_revisions[model] = rev
                ppl, eval_sec = float(row["perplexity"]), float(row["evaluation_seconds"])
                if not (math.isfinite(ppl) and ppl > 0 and math.isfinite(eval_sec) and eval_sec > 0):
                    raise RuntimeError(f"Invalid PPL or evaluation time: {row['model']} k={k}")
                key = (size, dropout, k)
                if key in data:
                    raise RuntimeError(f"Duplicate result for {key}")
                data[key] = Measurement(size, dropout, k, ppl, eval_sec, n, model, rev)

    expected = {(size, ad, k) for size in MODEL_SIZES for ad in DROPOUTS
                for k in range(NUM_LAYERS[size] + 1)}
    if set(data) != expected:
        missing, unexpected = expected - set(data), set(data) - expected
        raise RuntimeError(f"Missing {len(missing)} or unexpected {len(unexpected)} measurements. "
                           f"First missing: {sorted(missing)[:3]}")
    if len(settings) != 1:
        raise RuntimeError(f"Scorer/tokenizer differs between evaluations: {settings}")
    print(f"Validated {len(data)} results from {len(paths)} CSV files. "
          f"Scorer: {next(iter(settings))[0]}; reference policy: best")
    return data


def enriched(data: dict[tuple[int, float, int], Measurement]) -> dict:
    """Compute comparisons with fixed quality baseline and checkpoint-specific time baseline."""
    series = {}
    for size in MODEL_SIZES:
        quality_baseline = data[(size, 0.0, 0)].ppl
        for ad in DROPOUTS:
            time_baseline = data[(size, ad, 0)].evaluation_seconds
            rows = []
            for k in range(NUM_LAYERS[size] + 1):
                m = data[(size, ad, k)]
                rows.append({
                    "skipped": k,
                    "skipped_percent": 100 * k / m.num_layers,
                    "ppl_increase_percent": 100 * (m.ppl / quality_baseline - 1),
                    "evaluation_speedup": time_baseline / m.evaluation_seconds,
                })
            series[(size, ad)] = rows
    return series


def fmt_pct(x, _):
    if abs(x) < 1e-8:
        return "0%"
    return f"{x:,.0f}%" if abs(x) >= 10 else f"{x:g}%"


def percent_ticks(low: float, high: float) -> list[float]:
    candidates = [-25, -10, -5, 0, 10, 25, 100, 1_000, 10_000, 100_000, 1_000_000]
    return [x for x in candidates if low <= x <= high]


def setup_fonts():
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.19,
        "savefig.dpi": 220,
    })


def save_pair(fig, outdir: Path, stem: str):
    outdir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = outdir / f"{stem}.{ext}"
        fig.savefig(path, dpi=220, facecolor="white", bbox_inches="tight")
        print(f"Saved {path}")
    plt.close(fig)


def plot_normalized_depth(series: dict, outdir: Path):
    """Plot PPL increase vs. percentage of attention layers skipped.

    Layout:
        Top row:    Full range (0–100%)
        Bottom row: Practical range (20–80%)

    Columns:
        271M, 504M, 906M

    Each subplot contains all four attention-dropout configurations.
    """
    setup_fonts()

    fig, axes = plt.subplots(
        2, 3,
        figsize=(18, 10),
        sharex=False,
        sharey=False,
    )

    x_ranges = [
        (0, 100),   # Full range
        (20, 80),   # Practical range
    ]

    for row_idx, (xmin, xmax) in enumerate(x_ranges):

        for col_idx, size in enumerate(MODEL_SIZES):

            ax = axes[row_idx, col_idx]

            visible_ys = []

            # Plot all four attention-dropout configurations.
            for ad in DROPOUTS:

                pts = series[(size, ad)]

                x = [p["skipped_percent"] for p in pts]
                y = [p["ppl_increase_percent"] for p in pts]

                ax.plot(
                    x,
                    y,
                    color=AD_COLORS[ad],
                    marker=AD_MARKERS[ad],
                    markersize=4.0,
                    linewidth=1.8,
                    label=f"AD {ad:.1f}",
                )

                # Use only the visible range to determine y-axis limits.
                visible_ys.extend(
                    p["ppl_increase_percent"]
                    for p in pts
                    if xmin <= p["skipped_percent"] <= xmax
                )

            # --------------------------------------------------
            # Axis scaling
            # --------------------------------------------------

            ymin = min(
                0.0,
                math.floor(min(visible_ys) / 5) * 5,
            )

            # Allow a small negative range in the full-range plots
            # because some configurations outperform the baseline.
            if row_idx == 0:
                ymin = min(ymin, -5.0)

            ymax = max(100.0, max(visible_ys) * 1.15)

            ax.set_yscale(
                "symlog",
                linthresh=25,
                linscale=1,
            )

            ax.set_ylim(ymin, ymax)

            ax.set_yticks(percent_ticks(ymin, ymax))
            ax.yaxis.set_major_formatter(FuncFormatter(fmt_pct))

            # --------------------------------------------------
            # X-axis: percentage of layers skipped
            # --------------------------------------------------

            ax.set_xlim(xmin, xmax)

            if row_idx == 0:
                ax.set_xticks([0, 20, 40, 60, 80, 100])
            else:
                ax.set_xticks([20, 30, 40, 50, 60, 70, 80])

            ax.xaxis.set_major_formatter(
                FuncFormatter(lambda x, pos: f"{x:.0f}%")
            )

            # --------------------------------------------------
            # Titles and labels
            # --------------------------------------------------

            if row_idx == 0:
                ax.set_title(
                    f"Celerity {size}M",
                    fontsize=15,
                    pad=10,
                )
            else:
                ax.set_title(
                    f"Celerity {size}M — practical range",
                    fontsize=15,
                    pad=10,
                )

            ax.set_xlabel(
                "Final attention layers skipped (%)",
                fontsize=12,
            )

            ax.set_ylabel(
                "Percentage increase in LongBench PPL",
                fontsize=12,
            )

            # --------------------------------------------------
            # Grid and reference lines
            # --------------------------------------------------

            ax.grid(
                True,
                which="major",
                linewidth=0.8,
                alpha=0.20,
            )

            ax.axhline(
                0,
                color="0.6",
                linestyle="--",
                linewidth=0.9,
                alpha=0.6,
            )

            ax.axhline(
                25,
                color="0.65",
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

    # --------------------------------------------------
    # Figure title
    # --------------------------------------------------

    fig.suptitle(
        "Percentage Increase in LongBench PPL vs. Percentage of Attention Layers Skipped",
        fontsize=20,
        fontweight="bold",
        y=0.985,
    )

    fig.text(
        0.5,
        0.950,
        "Relative to AD = 0.0, layers skipped = 0 (within each model size)",
        ha="center",
        fontsize=11,
    )

    # --------------------------------------------------
    # Shared legend
    # --------------------------------------------------

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.025),
        ncol=4,
        frameon=True,
    )

    fig.subplots_adjust(
        top=0.87,
        bottom=0.13,
        left=0.08,
        right=0.985,
        hspace=0.33,
        wspace=0.23,
    )

    save_pair(
        fig,
        outdir,
        "attention_skip_relative_percentage_layers",
    )


def plot_speedup_tradeoff(series: dict, outdir: Path):
    """PPL degradation (horizontal) versus measured evaluation speedup (vertical)."""
    setup_fonts()
    fig, axes = plt.subplots(2, 3, figsize=(17.7, 10.0), sharey="row")
    for row_idx, practical_only in enumerate((False, True)):
        max_speedup = max(
            p["evaluation_speedup"] for (size, _), pts in series.items()
            for p in pts if not practical_only or p["skipped"] <= PRACTICAL_LIMIT[size]
        )
        for col, size in enumerate(MODEL_SIZES):
            ax = axes[row_idx, col]
            points_this_panel = []
            for ad in DROPOUTS:
                pts = series[(size, ad)]
                if practical_only:
                    pts = [p for p in pts if p["skipped"] <= PRACTICAL_LIMIT[size]]
                points_this_panel.extend(pts)
                ax.plot(
                    [p["ppl_increase_percent"] for p in pts],
                    [p["evaluation_speedup"] for p in pts],
                    color=AD_COLORS[ad], marker=AD_MARKERS[ad],
                    markersize=4.0, lw=1.65, label=f"AD {ad:.1f}",
                )
            xs = [p["ppl_increase_percent"] for p in points_this_panel]
            ax.set_xscale("symlog", linthresh=25, linscale=1)
            xlow = min(-5.0, math.floor(min(xs) / 5) * 5)
            xhigh = max(30.0, max(xs) * 1.18)
            ax.set_xlim(xlow, xhigh)
            ax.set_xticks([x for x in percent_ticks(xlow, xhigh) if x >= 0])
            ax.xaxis.set_major_formatter(FuncFormatter(fmt_pct))
            ax.set_ylim(0.95, max_speedup * 1.065)
            ax.axvline(0, color="0.6", ls="--", lw=0.9)
            ax.axhline(1.0, color="0.6", ls=":", lw=0.8)
            ax.grid(True, which="major", linewidth=0.75)
            if practical_only:
                ax.set_title(f"Celerity {size}M — practical: 0–{PRACTICAL_LIMIT[size]} skipped")
            else:
                ax.set_title(f"Celerity {size}M — full: 0–{NUM_LAYERS[size]} skipped")
            if row_idx == 1:
                ax.set_xlabel("Increase in LongBench PPL (vs AD 0.0, skip 0)")
        axes[row_idx, 0].set_ylabel("Evaluation speedup (×)")
    fig.suptitle("Evaluation Speedup vs. Perplexity Degradation",
                 fontsize=20, fontweight="bold", y=0.986)
    fig.text(0.5, 0.950,
             "Speedup = evaluation_seconds at skip 0 / evaluation_seconds at skip k (same checkpoint)",
             ha="center", fontsize=11)
    fig.text(0.5, 0.026,
             "Evaluation wall-clock only; model loading excluded. All runs: 240 LongBench examples, best-reference, 8K context.",
             ha="center", fontsize=9.5, color="0.3")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.049),
               ncol=4, frameon=True)
    fig.subplots_adjust(top=0.875, bottom=0.155, left=0.075, right=0.985,
                        hspace=0.36, wspace=0.16)
    save_pair(fig, outdir, "attention_skip_speedup_vs_ppl")


def main():
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path,
                        default=repo_root / "results" / "attention_skip_8k_20tpp")
    parser.add_argument("--output-dir", type=Path,
                        default=repo_root / "reports" / "attention_skip_8k_20tpp")
    args = parser.parse_args()
    data = load_results(args.results_dir)
    series = enriched(data)
    plot_normalized_depth(series, args.output_dir)
    plot_speedup_tradeoff(series, args.output_dir)
    print("Done. Existing figures and attention_skip_thresholds.csv were not touched.")


if __name__ == "__main__":
    main()
