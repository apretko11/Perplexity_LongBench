from pathlib import Path
import json
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

ROOT = Path.home() / "Perplexity_LongBench"
TASKS = ROOT / "experiments/celerity_all_16k_bf16/tasks"
OUT = ROOT / "results/mostafa_20261023"
OUT.mkdir(parents=True, exist_ok=True)

SIZES = [271, 504, 906]

VARIANTS = [
    ("AD 0.1", "ad0p1", "Uniform AD"),
    ("AD 0.2", "ad0p2", "Uniform AD"),
    ("AD 0.4", "ad0p4", "Uniform AD"),
    ("ILD 0→0.2", "ad0p2-ild", "ILD"),
    ("ILD 0→0.4", "ad0p4-ild", "ILD"),
    ("ILD 0→0.8", "ad0p8-ild", "ILD"),
]


def read(size, suffix):
    path = TASKS / f"celerity-{size}m-16k-{suffix}.jsonl"

    rows = [
        json.loads(x)
        for x in path.read_text().splitlines()
        if x.strip()
    ]

    return {x["task"]: x for x in rows}


records = []

for size in SIZES:
    baseline = read(size, "ad0p0")

    for label, suffix, kind in VARIANTS:
        treatment = read(size, suffix)

        assert set(baseline) == set(treatment)

        for task in baseline:
            a = baseline[task]
            b = treatment[task]

            assert int(a["tokens_scored"]) == int(b["tokens_scored"])

            delta_nll = (
                float(b["avg_nll"])
                - float(a["avg_nll"])
            )

            records.append({
                "size_m": size,
                "variant": label,
                "kind": kind,
                "task": task,
                "delta_nll": delta_nll,
                "ppl_change_pct": 100 * math.expm1(delta_nll),
            })

df = pd.DataFrame(records)
df.to_csv(
    OUT / "longbench_16k_all_variants.csv",
    index=False,
)


# ================================================================
# FIGURE 5
# Average over BOTH tasks and dropout rates, separately for
# Uniform AD and ILD.
#
# Average in log-PPL/NLL space first, then convert to PPL %.
# ================================================================

summary = (
    df.groupby(["size_m", "kind"], as_index=False)
      ["delta_nll"]
      .mean()
)

summary["ppl_change_pct"] = (
    100 * np.expm1(summary["delta_nll"])
)

summary.to_csv(
    OUT / "05_longbench_scale_resilience_v2.csv",
    index=False,
)

fig, ax = plt.subplots(figsize=(8.5, 5.5))

xmap = {271: 0, 504: 1, 906: 2}

for kind in ["Uniform AD", "ILD"]:
    g = summary[summary["kind"] == kind].sort_values("size_m")

    xs = [xmap[x] for x in g["size_m"]]
    ys = g["ppl_change_pct"].to_numpy()

    ax.plot(
        xs,
        ys,
        marker="o",
        linewidth=2.5,
        label=kind,
    )

    for x, y in zip(xs, ys):
        ax.annotate(
            f"{y:+.1f}%",
            (x, y),
            xytext=(0, 8 if y >= 0 else -16),
            textcoords="offset points",
            ha="center",
        )

ax.axhline(0, linestyle="--", linewidth=1)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["271M", "504M", "906M"])

ax.set_xlabel("Model size")
ax.set_ylabel(
    "Mean task-balanced PPL change vs. no dropout (%)"
)

ax.set_title(
    "The downstream cost of attention dropout reverses with model scale\n"
    "Average across three dropout budgets and 16 LongBench tasks"
)

ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()

for ext in ("png", "pdf"):
    fig.savefig(
        OUT / f"05_longbench_scale_resilience_v2.{ext}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)

print("\n===== LONGEBENCH SCALE STORY V2 =====")
print(
    summary[
        ["size_m", "kind", "ppl_change_pct"]
    ].to_string(index=False)
)


# ================================================================
# FIGURE 6
# 271M vs 906M task heatmaps, ALL SIX variants.
# ================================================================

show = df[df["size_m"].isin([271, 906])]

# Order tasks by how much the 906M variants benefit on average.
task_order = (
    show[show["size_m"] == 906]
    .groupby("task")["delta_nll"]
    .mean()
    .sort_values()
    .index
    .tolist()
)

variant_order = [x[0] for x in VARIANTS]

bound = max(
    abs(show["delta_nll"].min()),
    abs(show["delta_nll"].max()),
)

fig, axes = plt.subplots(
    1,
    2,
    figsize=(15.5, 9),
    sharey=True,
    constrained_layout=True,
)

for ax, size in zip(axes, [271, 906]):
    sub = show[show["size_m"] == size]

    nll = (
        sub.pivot(
            index="task",
            columns="variant",
            values="delta_nll",
        )
        .reindex(
            index=task_order,
            columns=variant_order,
        )
    )

    ppl = (
        sub.pivot(
            index="task",
            columns="variant",
            values="ppl_change_pct",
        )
        .reindex(
            index=task_order,
            columns=variant_order,
        )
    )

    im = ax.imshow(
        nll.values,
        aspect="auto",
        cmap="RdBu_r",
        norm=TwoSlopeNorm(
            vmin=-bound,
            vcenter=0,
            vmax=bound,
        ),
    )

    ax.set_xticks(range(len(variant_order)))
    ax.set_xticklabels(
        variant_order,
        rotation=35,
        ha="right",
    )

    ax.set_yticks(range(len(task_order)))
    ax.set_yticklabels(task_order)

    ax.set_title(f"{size}M")

    for i in range(len(task_order)):
        for j in range(len(variant_order)):
            p = ppl.iloc[i, j]
            d = nll.iloc[i, j]

            ax.text(
                j,
                i,
                f"{p:+.0f}%",
                ha="center",
                va="center",
                fontsize=8,
                color=(
                    "white"
                    if abs(d) > 0.55 * bound
                    else "black"
                ),
            )

fig.colorbar(
    im,
    ax=axes,
    shrink=0.82,
    pad=0.025,
    label="Δ NLL vs. no-dropout baseline",
)

fig.suptitle(
    "The task-level effect of attention dropout changes dramatically with scale\n"
    "Cell labels are PPL change; negative = better",
    fontsize=16,
)

for ext in ("png", "pdf"):
    fig.savefig(
        OUT / f"06_longbench_tasks_271_vs_906_v2.{ext}",
        dpi=300,
        bbox_inches="tight",
    )

plt.close(fig)

print("PASS: refined LongBench figures written")
