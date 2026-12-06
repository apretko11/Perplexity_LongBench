from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.home() / "Perplexity_LongBench"

# Prefer tracked report copies if present; otherwise use generated results.
REPORT = ROOT / "reports" / "dropout_meeting"
RESULT = ROOT / "results" / "dropout_meeting"

SRC = REPORT if (REPORT / "attention_dropout.csv").exists() else RESULT

OUT = ROOT / "results" / "mostafa_20261023"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, stem):
    fig.savefig(
        OUT / f"{stem}.png",
        dpi=300,
        bbox_inches="tight",
    )
    fig.savefig(
        OUT / f"{stem}.pdf",
        bbox_inches="tight",
    )
    plt.close(fig)

    print("WROTE:", OUT / f"{stem}.png")
    print("WROTE:", OUT / f"{stem}.pdf")


# =====================================================================
# FIGURE 5
# Average downstream effect vs model scale.
#
# Uses task-balanced PPL change because each LongBench task then
# contributes equally.
#
# Negative = dropout is better.
# =====================================================================

df = pd.read_csv(SRC / "attention_dropout.csv")

required = {
    "comparison",
    "size_m",
    "trained_context",
    "evaluation_context",
    "control_model",
    "treatment_model",
    "control_ppl",
    "treatment_ppl",
    "ppl_change_pct",
    "task_balanced_change_pct",
}

missing = required - set(df.columns)
if missing:
    raise RuntimeError(
        f"attention_dropout.csv missing columns: {sorted(missing)}\n"
        f"actual columns: {list(df.columns)}"
    )

# Keep matched training/evaluation contexts.
same_context = (
    df["trained_context"].astype(str)
    == df["evaluation_context"].astype(str)
)

d = df.loc[same_context].copy()

d["kind"] = np.where(
    d["treatment_model"]
      .astype(str)
      .str.lower()
      .str.contains("ild"),
    "ILD",
    "Uniform AD",
)

# Mean across dropout rates and available matched contexts.
summary = (
    d.groupby(["size_m", "kind"], as_index=False)
     ["task_balanced_change_pct"]
     .mean()
)

summary.to_csv(
    OUT / "05_longbench_scale_resilience.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(8.5, 5.6))

for kind, g in summary.groupby("kind"):
    g = g.sort_values("size_m")

    ax.plot(
        g["size_m"],
        g["task_balanced_change_pct"],
        marker="o",
        linewidth=2.2,
        label=kind,
    )

    for _, row in g.iterrows():
        y = row["task_balanced_change_pct"]

        ax.annotate(
            f"{y:+.1f}%",
            (row["size_m"], y),
            xytext=(0, 8 if y >= 0 else -16),
            textcoords="offset points",
            ha="center",
        )

ax.axhline(0, linewidth=1, linestyle="--")
ax.set_xscale("log")
ax.set_xticks([271, 504, 906])
ax.set_xticklabels(["271M", "504M", "906M"])

ax.set_xlabel("Model size")
ax.set_ylabel("Mean task-balanced PPL change vs. no dropout (%)")
ax.set_title(
    "Larger models are more resilient to attention dropout\n"
    "Negative = lower downstream perplexity"
)
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
save(fig, "05_longbench_scale_resilience")


print()
print("===== LONGBENCH SCALE STORY =====")
print(summary.to_string(index=False))
print()


# =====================================================================
# FIGURE 6
# One task heatmap comparing ONLY 271M and 906M.
#
# Color = delta NLL (more numerically stable).
# Text annotation = PPL percentage change.
# =====================================================================

task_csv = SRC / "dropout_rates_ild_vs_baseline_16k.csv"
tdf = pd.read_csv(task_csv)

needed = {
    "comparison",
    "control",
    "treatment",
    "size_m",
    "task",
    "ppl_change_pct",
    "delta_nll",
    "answer_tokens",
}

missing = needed - set(tdf.columns)
if missing:
    raise RuntimeError(
        f"{task_csv.name} missing columns: {sorted(missing)}\n"
        f"actual columns: {list(tdf.columns)}"
    )

tdf = tdf[tdf["size_m"].isin([271, 906])].copy()

comparison_order = list(
    dict.fromkeys(tdf["comparison"].tolist())
)

task_order = list(
    dict.fromkeys(tdf["task"].tolist())
)

pretty = {
    "ad0p1_vs_ad0p0": "AD 0.1",
    "ad0p2_vs_ad0p0": "AD 0.2",
    "ad0p2_ild_vs_ad0p0": "ILD 0→0.2",
    "ad0p4_vs_ad0p0": "AD 0.4",
    "ad0p4_ild_vs_ad0p0": "ILD 0→0.4",
    "ad0p8_ild_vs_ad0p0": "ILD 0→0.8",
}

# Shared color range over both model sizes.
max_abs = max(
    abs(float(tdf["delta_nll"].min())),
    abs(float(tdf["delta_nll"].max())),
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, max(7, len(task_order) * 0.48)),
    sharey=True,
)

last_im = None

for ax, size in zip(axes, [271, 906]):
    sub = tdf[tdf["size_m"] == size]

    nll = (
        sub.pivot(
            index="task",
            columns="comparison",
            values="delta_nll",
        )
        .reindex(index=task_order, columns=comparison_order)
    )

    ppl = (
        sub.pivot(
            index="task",
            columns="comparison",
            values="ppl_change_pct",
        )
        .reindex(index=task_order, columns=comparison_order)
    )

    last_im = ax.imshow(
        nll.values,
        cmap="RdBu_r",
        vmin=-max_abs,
        vmax=max_abs,
        aspect="auto",
    )

    ax.set_xticks(np.arange(len(comparison_order)))
    ax.set_xticklabels(
        [pretty.get(x, x) for x in comparison_order],
        rotation=35,
        ha="right",
    )

    ax.set_yticks(np.arange(len(task_order)))
    ax.set_yticklabels(task_order)
    ax.set_title(f"{size}M")

    for i in range(len(task_order)):
        for j in range(len(comparison_order)):
            val = ppl.iloc[i, j]

            if pd.isna(val):
                continue

            ax.text(
                j,
                i,
                f"{val:+.0f}%",
                ha="center",
                va="center",
                fontsize=8,
            )

fig.colorbar(
    last_im,
    ax=axes.ravel().tolist(),
    label="Δ NLL vs. no-dropout baseline",
)

fig.suptitle(
    "Attention dropout becomes more useful at larger scale\n"
    "Cell text = task PPL change; negative is better",
    fontsize=16,
)

fig.subplots_adjust(
    left=0.13,
    right=0.92,
    top=0.90,
    bottom=0.18,
    wspace=0.08,
)

save(fig, "06_longbench_tasks_271_vs_906")


# =====================================================================
# FIGURE 7
# Existing context-sensitivity figure.
# =====================================================================

source_fig = RESULT / "figures" / "03_dropout_context_sensitivity.png"

if source_fig.exists():
    import shutil

    shutil.copy2(
        source_fig,
        OUT / "07_context_sensitivity.png",
    )

    print(
        "WROTE:",
        OUT / "07_context_sensitivity.png",
    )
else:
    print(
        "WARNING: context-sensitivity source figure not found:",
        source_fig,
    )


print()
print("PASS: Mostafa LongBench figures complete")
