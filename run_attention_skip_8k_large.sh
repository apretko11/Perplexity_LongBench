#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

MANIFEST="experiments/attention_skip_8k_20tpp_large/manifest.json"
SUBSET="experiments/attention_skip_8k_20tpp_large/manifest_min31.json"

export HF_HUB_CACHE="$PWD/.cache/attention_skip_8k_20tpp_large"

# Support validation on a CPU-only laptop.
EXTRA_ARGS=()
LIST_ONLY=0
MAX_SKIP=40

case "${1:-}" in
    "")
        OUT="results/attention_skip_8k_20tpp_large_chunked_softmax"
        ;;
    --pilot)
        OUT="results/attention_skip_8k_20tpp_large_chunked_softmax"
        MAX_SKIP=0
        ;;
    --list-only)
        LIST_ONLY=1
        EXTRA_ARGS+=(--list-only)
        OUT="$(mktemp -d)"
        trap 'rm -rf -- "$OUT"' EXIT
        ;;
    *)
        echo "Usage: $0 [--list-only|--pilot]"
        exit 1
        ;;
esac

test -f "$MANIFEST"
test -f "$SUBSET"

echo "===== LARGER-MODEL ATTENTION SKIPPING ====="
echo "Full manifest: $MANIFEST"
echo "Subset manifest: $SUBSET"
echo "Output directory: $OUT"
echo "HF cache: $HF_HUB_CACHE"
echo "List-only mode: $LIST_ONLY"

for skip in $(seq 0 "$MAX_SKIP"); do

    if (( skip <= 30 )); then
        SOURCE="$MANIFEST"
        EXPECTED_MODELS=6
    else
        SOURCE="$SUBSET"
        EXPECTED_MODELS=3
    fi

    # Preserve the original campaign's disk-space safeguard.
    if (( LIST_ONLY == 0 )); then
        if (( $(df -B1 --output=avail . | tail -1) < 8*1024*1024*1024 )); then
            echo "ERROR: Insufficient available disk space"
            exit 1
        fi
    fi

    printf -v TAG "skip%03d" "$skip"

    echo
    echo "============================================================"
    echo "Skipping $skip attention layers"
    echo "Expected models: $EXPECTED_MODELS"
    echo "Source manifest: $SOURCE"
    date

    python -u benchmark_celerity_attention_skip.py \
        --source-manifest "$SOURCE" \
        --min-trained-context 8192 \
        --common-context 8192 \
        --examples-per-task 15 \
        --limit-models 0 \
        --order name \
        --dtype bfloat16 \
        --chunk-attention-softmax \
        --device cuda \
        --num-skipped "$skip" \
        --output-dir "$OUT/$TAG" \
        "${EXTRA_ARGS[@]}"

done

if (( LIST_ONLY == 1 )); then

    # Verify all manifests actually produced by the benchmark.
    python - "$OUT" "$MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
source = json.loads(Path(sys.argv[2]).read_text())

total = 0
counts = {1810: 0, 3900: 0}

for skip in range(41):

    path = out / f"skip{skip:03d}" / "manifest.json"

    assert path.is_file(), path

    manifest = json.loads(path.read_text())

    expected = [
        m for m in source["models"]
        if m["num_hidden_layers"] >= skip
    ]

    assert manifest["models"] == expected

    assert manifest["settings"]["attention_skip_num_skipped"] == skip
    assert manifest["settings"]["common_context"] == 8192
    assert manifest["settings"]["reference_policy"] == "best"
    assert manifest["settings"]["dtype"] == "bfloat16"
    assert manifest["settings"]["attention_softmax"] == "fp32_per_head_inplace_v1"

    for key in (
        "longbench_revision",
        "sample_indices",
        "sample_id_digest",
    ):
        assert manifest[key] == source[key]

    for model in manifest["models"]:

        size = (
            1810 if "celerity-1810m-" in model["model"]
            else 3900
        )

        counts[size] += 1

    total += len(manifest["models"])

assert counts[1810] == 93
assert counts[3900] == 123
assert total == 216

print()
print("PASS: All 41 skipping levels validated")
print("PASS: All model revisions preserved")
print("PASS: All frozen LongBench samples preserved")
print("PASS: 93 evaluations for the 1.8B models")
print("PASS: 123 evaluations for the 3.9B models")
print("PASS: 216 total evaluations")
PY

    echo "ALL ATTENTION SKIPPING MANIFEST CHECKS PASSED"

else

    if (( MAX_SKIP == 0 )); then
        echo "ALL SIX BASELINE PILOT EVALUATIONS COMPLETED"
    else
        echo "ALL LARGER-MODEL ATTENTION SKIPPING EVALUATIONS COMPLETED"
    fi

fi

date
