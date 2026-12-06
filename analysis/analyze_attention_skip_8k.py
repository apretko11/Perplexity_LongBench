import pandas as pd
from pathlib import Path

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
assert df["model"].nunique() == 12

df["model_size"] = df["model"].str.extract(r"celerity-(\d+)m").astype(int)
df["dropout"] = df["model"].str.extract(r"-ad(\d+p\d+)")[0].str.replace("p", ".").astype(float)

rows = []

for (size, dropout), group in df.groupby(["model_size", "dropout"]):
    group = group.sort_values("num_skipped").copy()

    depth = int(group["num_layers"].iloc[0])

    assert group["num_skipped"].tolist() == list(range(depth + 1))

    baseline = group["perplexity"].iloc[0]

    row = {
        "Model (M)": size,
        "AD": dropout,
        "Layers": depth,
        "Baseline PPL": round(baseline, 4),
    }

    for threshold in [10, 25, 50, 100]:
        max_skip = 0

        for _, result in group.iterrows():
            increase = 100 * (result["perplexity"] / baseline - 1)

            if increase > threshold:
                break

            max_skip = int(result["num_skipped"])

        row[f"+{threshold}% PPL"] = max_skip

    rows.append(row)

summary = pd.DataFrame(rows)

print(summary.to_string(index=False))

summary.to_csv(OUT / "attention_skip_thresholds.csv", index=False)

print("\nSaved:", OUT / "attention_skip_thresholds.csv")
