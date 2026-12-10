#!/usr/bin/env python3
"""Prepare the larger-model attention-skipping campaign.

Reuse the exact LongBench dataset revision, frozen examples,
sample identity digests, and evaluation settings from the
completed 271M-906M campaign.
"""

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent

SOURCE = (
    ROOT / "experiments/attention_skip_8k_20tpp/manifest.json"
)

OUT = (
    ROOT / "experiments/attention_skip_8k_20tpp_large"
)


# Hugging Face revisions verified against the original
# archived Cerebras conversion records on December 10, 2026.

SPECS = [
    (
        1810, "ad0p0", 30,
        "151b7541424ce07e98361c44e1fb91dcd6592109",
    ),
    (
        1810, "ad0p8-ild", 30,
        "895c020d405e7cb8ecc9a9b92610f4096ff03936",
    ),
    (
        1810, "ad0p99-ild", 30,
        "31c512f7329f1a94676495f70a33ecf59ef9431c",
    ),
    (
        3900, "ad0p0", 40,
        "b934c2376237a6fa88691a9c4dc3a7adeb50fc7d",
    ),
    (
        3900, "ad0p8-ild", 40,
        "4c4043c1fac671c4a78a3828103a0f02d277b37f",
    ),
    (
        3900, "ad0p99-ild", 40,
        "e4cba7eddf6d735bbb713cc3bbfe5db7dca838fc",
    ),
]


# ============================================================
# Verify original campaign
# ============================================================

source_bytes = SOURCE.read_bytes()

source_sha = hashlib.sha256(source_bytes).hexdigest()

old = json.loads(source_bytes)

assert old["version"] == 3
assert old["source_kind"] == "attention_skip_8k_20tpp"
assert len(old["models"]) == 12

settings = old["settings"]

assert settings["common_context"] == 8192
assert settings["min_trained_context"] == 8192
assert settings["examples_per_task"] == 15
assert settings["reference_policy"] == "best"
assert settings["dtype"] == "bfloat16"

assert settings["scorer"] == (
    "longbench_perplexity.answer_conditional_ppl"
)

assert len(settings["tasks"]) == 16
assert old["longbench_revision"]

for task in settings["tasks"]:

    indices = old["sample_indices"][task]

    assert len(indices) == 15
    assert len(set(indices)) == 15
    assert old["sample_id_digest"][task]


total_examples = sum(
    len(indices)
    for indices in old["sample_indices"].values()
)

assert total_examples == 240

print("PASS: Original campaign manifest validated")
print("PASS: All 240 frozen LongBench examples retained")
print("Source SHA256:", source_sha)


# ============================================================
# Create larger-model specifications
# ============================================================

models = []

for size, variant, layers, revision in SPECS:

    repo = f"adpretko/celerity-{size}m-8k-{variant}"

    models.append({
        "model": repo,
        "revision": revision,
        "trained_context_tokens": 8192,
        "model_type": "celerity",
        "vocab_size": 128256,
        "num_hidden_layers": layers,
    })

    print(
        f"PASS: {repo:44s} "
        f"layers={layers:2d} revision={revision}"
    )

assert len(models) == 6

assert len({
    m["model"] for m in models
}) == 6


# ============================================================
# Create new campaign manifest
# ============================================================

manifest = copy.deepcopy(old)

manifest["created_utc"] = (
    datetime.now(timezone.utc).isoformat()
)

manifest["models"] = models
manifest["total_celerity_repositories"] = 6
manifest["excluded_models"] = []

manifest["source_manifest"] = str(
    SOURCE.relative_to(ROOT)
)

manifest["settings"]["source_manifest_sha256"] = source_sha

# Preserve all frozen evaluation inputs.

for key in (
    "longbench_revision",
    "sample_indices",
    "sample_id_digest",
):

    assert manifest[key] == old[key]

for key, value in old["settings"].items():

    if key != "source_manifest_sha256":
        assert manifest["settings"][key] == value


# ============================================================
# Create subset manifest for skip counts 31-40
# ============================================================

subset = copy.deepcopy(manifest)

subset["models"] = [
    m for m in models
    if m["num_hidden_layers"] >= 31
]

assert len(subset["models"]) == 3

assert all(
    m["num_hidden_layers"] == 40
    for m in subset["models"]
)


# ============================================================
# Validate full evaluation grid
# ============================================================

counts = {}

for skip in range(41):

    selected = (
        manifest["models"]
        if skip <= 30
        else subset["models"]
    )

    assert all(
        skip <= m["num_hidden_layers"]
        for m in selected
    )

    counts[skip] = len(selected)

assert sum(counts.values()) == 216

assert sum(
    m["num_hidden_layers"] + 1
    for m in models
) == 216


# ============================================================
# Save manifests without overwriting existing files
# ============================================================

OUT.mkdir(parents=True, exist_ok=True)

outputs = {
    OUT / "manifest.json": manifest,
    OUT / "manifest_min31.json": subset,
}

for path in outputs:

    assert not path.exists(), (
        f"Refusing to overwrite existing manifest: {path}"
    )

for path, data in outputs.items():

    with path.open("x") as f:
        json.dump(data, f, indent=2)
        f.write("\n")

    print("Saved:", path.relative_to(ROOT))


# Verify original manifest remains unchanged.

assert hashlib.sha256(
    SOURCE.read_bytes()
).hexdigest() == source_sha

print()
print("=" * 72)
print("PASS: Six revision-pinned models")
print("PASS: 240 identical LongBench examples")
print("PASS: 93 evaluations for the 1.8B models")
print("PASS: 123 evaluations for the 3.9B models")
print("PASS: 216 total evaluations")
print("PASS: Original campaign manifest unchanged")
print("=" * 72)
