#!/usr/bin/env bash
set -euo pipefail

cd "$HOME/Perplexity_LongBench"

MANIFEST="experiments/attention_skip_8k_20tpp/manifest.json"
OUT="results/attention_skip_8k_20tpp"

export HF_HUB_CACHE="$PWD/.cache/attention_skip_8k_20tpp"

# Create subset manifests for the higher skip counts.
python - <<'PY'
import json
from pathlib import Path

path = Path("experiments/attention_skip_8k_20tpp/manifest.json")
source = json.loads(path.read_text())

for minimum, count in [(14, 8), (18, 4)]:
    subset = dict(source)
    subset["models"] = [
        m for m in source["models"]
        if m["num_hidden_layers"] >= minimum
    ]

    assert len(subset["models"]) == count

    target = path.with_name(f"manifest_min{minimum}.json")
    target.write_text(json.dumps(subset, indent=2) + "\n")

    print(f"PASS: {target} — {count} models")
PY

for skip in $(seq 0 23); do

    if (( skip <= 13 )); then
        SOURCE="$MANIFEST"
    elif (( skip <= 17 )); then
        SOURCE="experiments/attention_skip_8k_20tpp/manifest_min14.json"
    else
        SOURCE="experiments/attention_skip_8k_20tpp/manifest_min18.json"
    fi

    # Stop if available disk space falls below 8 GiB.
    if (( $(df -B1 --output=avail . | tail -1) < 8*1024*1024*1024 )); then
        echo "ERROR: Insufficient available disk space"
        exit 1
    fi

    printf -v TAG "skip%03d" "$skip"

    echo "===== Skipping $skip attention layers ====="
    date

    python -u benchmark_celerity_attention_skip.py \
        --source-manifest "$SOURCE" \
        --min-trained-context 8192 \
        --common-context 8192 \
        --examples-per-task 15 \
        --limit-models 0 \
        --order name \
        --dtype bfloat16 \
        --device cuda \
        --num-skipped "$skip" \
        --output-dir "$OUT/$TAG"

done

echo "ALL ATTENTION SKIPPING EVALUATIONS COMPLETED"
date
