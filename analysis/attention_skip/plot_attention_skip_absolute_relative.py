from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullLocator, MaxNLocator

ROOT = Path("results/attention_skip_8k_20tpp")
OUT = Path("reports/attention_skip_8k_20tpp")
OUT.mkdir(parents=True, exist_ok=True)

df = pd.concat(
    [pd.read_csv(p) for p in sorted(ROOT.glob("skip*/summary.csv"))],
    ignore_index=True,
)

assert len(df) == 224
assert df["status"].eq("ok").all()
assert df["example_count"].eq(240).all()

df["size"] = df["model"].str.extract(
    r"celerity-(\d+)m"
)[0].astype(int)

df["dropout"] = df["model"].str.extract(
    r"-ad(\d+p\d+)"
)[0].str.replace("p", ".").astype(float)

SIZES = [271, 504, 906]
DROPOUTS = [0.0, 0.2, 0.4, 0.8]

DEPTHS = {
    271: 13,
    504: 17,
    906: 23,
}

PRACTICAL = {
    271: 7,
    504: 9,
    906: 12,
}

STYLES = {
    0.0: ("#555555", "o"),
    0.2: ("#0072B2", "s"),
    0.4: ("#009E73", "^"),
    0.8: ("#D55E00", "D"),
}

plt.rcParams.update({
    "font.size": 13,
    "axes.labelsize": 14,
    "axes.titlesize": 16,
    "legend.fontsize": 13,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Common baseline for each model size:
# AD 0.0, zero attention layers skipped.

baselines = {}

for size in SIZES:
    baseline = df[
        (df["size"] == size)
        & (df["dropout"] == 0.0)
        & (df["num_skipped"] == 0)
    ]

    assert len(baseline) == 1
    baselines[size] = baseline["perplexity"].iloc[0]

    for dropout in DROPOUTS:
        group = df[
            (df["size"] == size)
            & (df["dropout"] == dropout)
        ].sort_values("num_skipped")

        assert group["num_skipped"].tolist() == list(
            range(DEPTHS[size] + 1)
        )

df["ppl_increase_pct"] = 100 * (
    df["perplexity"] / df["size"].map(baselines) - 1
)

def make_figure(relative=False):

    fig, axes = plt.subplots(2, 3, figsize=(19, 10))

    for col, size in enumerate(SIZES):

        for row in range(2):

            ax = axes[row, col]

            max_skip = (
                DEPTHS[size] if row == 0
                else PRACTICAL[size]
            )

            for dropout in DROPOUTS:

                group = df[
                    (df["size"] == size)
                    & (df["dropout"] == dropout)
                    & (df["num_skipped"] <= max_skip)
                ].sort_values("num_skipped")

                color, marker = STYLES[dropout]

                metric = (
                    "ppl_increase_pct" if relative
                    else "perplexity"
                )

                ax.plot(
                    group["num_skipped"],
                    group[metric],
                    color=color,
                    marker=marker,
                    linewidth=2,
                    markersize=5,
                    label=f"AD {dropout:.1f}",
                )

            suffix = "" if row == 0 else " — practical range"

            ax.set_title(f"Celerity {size}M{suffix}")
            ax.set_xlim(0, max_skip)
            ax.set_xlabel("Number of final attention layers skipped")
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.grid(alpha=0.2)

            # Use common Y-axis limits across all three model sizes.
            if row == 0:
                values = df[metric]
            else:
                values = df.loc[
                    df["num_skipped"] <= df["size"].map(PRACTICAL),
                    metric,
                ]

            if relative:

                ax.set_ylabel("Percentage increase in PPL")

                ax.set_yscale("symlog", linthresh=25)

                ymin = min(0, values.min()) - 1
                ymax = values.max() * 1.15

                if row == 0:
                    ticks = [
                        0, 10, 25, 100, 1000,
                        10000, 100000, 1000000
                    ]
                else:
                    ticks = [
                        0, 10, 25, 50, 100,
                        250, 500, 1000, 2000
                    ]

                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{v:,.0f}%")
                )

                for threshold in [0, 10, 25]:
                    ax.axhline(
                        threshold,
                        color="gray",
                        linestyle="--",
                        linewidth=0.8,
                        alpha=0.5,
                    )

            else:

                ax.set_ylabel("LongBench perplexity")
                ax.set_yscale("log")

                ymin = values.min() * 0.90
                ymax = values.max() * 1.15

                if row == 0:
                    ticks = [10, 100, 1000, 10000, 100000]
                else:
                    ticks = [10, 20, 30, 50, 100, 200, 500]

                ax.yaxis.set_major_formatter(
                    FuncFormatter(lambda v, _: f"{v:,.0f}")
                )

            ax.set_yticks([
                t for t in ticks if ymin <= t <= ymax
            ])

            ax.yaxis.set_minor_locator(NullLocator())
            ax.set_ylim(ymin, ymax)


    if relative:
        title = (
            "Percentage Increase in PPL Relative to "
            "AD = 0.0, Layers Skipped = 0"
        )
        filename = "attention_skip_relative_ad0"
    else:
        title = (
            "Absolute LongBench Perplexity vs. "
            "Number of Attention Layers Skipped"
        )
        filename = "attention_skip_absolute"

    fig.suptitle(
        title,
        fontsize=21,
        fontweight="bold",
    )

    handles, labels = axes[0, 0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
    )

    fig.tight_layout(rect=[0, 0.06, 1, 0.94])

    for extension in ["png", "pdf"]:
        path = OUT / f"{filename}.{extension}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print("Saved:", path)

    plt.close(fig)

make_figure(relative=False)
make_figure(relative=True)
