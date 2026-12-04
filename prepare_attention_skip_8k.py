import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import HfApi, hf_hub_download

from benchmark_celerity_attention_skip import (
    read_checkpoint_config,
    sha_json,
    atomic_json,
)

SOURCE = Path(
    "experiments/celerity_all_4k_a6000_bf16/manifest.json"
)

OUT = Path(
    "experiments/attention_skip_8k_20tpp/manifest.json"
)

old = json.loads(SOURCE.read_text())
original_models = {m["model"]: m for m in old["models"]}

api = HfApi()
models = []

# Select exactly the 12 original 8K models.

for size in [271, 504, 906]:
    for variant in [
        "ad0p0", "ad0p2-ild",
        "ad0p4-ild", "ad0p8-ild"
    ]:
        repo = f"adpretko/celerity-{size}m-8k-{variant}"

        assert repo in original_models, repo

        previous = original_models[repo]["revision"]
        revision = api.model_info(repo).sha
        assert revision

        spec = read_checkpoint_config(repo, revision)
        assert spec["trained_context_tokens"] == 8192

        config = json.loads(Path(hf_hub_download(
            repo_id=repo,
            filename="config.json",
            revision=revision
        )).read_text())

        spec["num_hidden_layers"] = config["num_hidden_layers"]
        spec["previous_revision"] = previous
        models.append(spec)

        status = "UNCHANGED" if revision == previous else "UPDATED"

        print(
            f"PASS: {repo:42s} "
            f"layers={spec['num_hidden_layers']:2d} "
            f"{status}"
        )

assert len(models) == 12

settings = dict(old["settings"])
settings.update({
    "model_order": "name",
    "examples_per_task": 15,
    "common_context": 8192,
    "min_trained_context": 8192,
    "reference_policy": "best",
    "source_manifest_sha256": hashlib.sha256(
        SOURCE.read_bytes()
    ).hexdigest(),
})

indices = {}
digests = {}

# Retain the original five examples and add ten new ones.

for task in settings["tasks"]:
    ds = load_dataset(
        settings["dataset"],
        task,
        split="test",
        trust_remote_code=True,
        revision=old["longbench_revision"]
    )

    original = old["sample_indices"][task]

    def identity(ids):
        return sha_json([
            (str(ds[i].get("_id", "")), str(ds[i]["answers"][0]))
            for i in ids
        ])

    assert len(original) == 5
    assert identity(original) == old["sample_id_digest"][task]

    available = [
        i for i, row in enumerate(ds)
        if i not in original
        and row.get("answers")
        and str(row["answers"][0]).strip()
    ]

    salt = int.from_bytes(
        hashlib.sha256(task.encode()).digest()[:8], "big"
    )

    rng = random.Random(settings["seed"] ^ salt)

    selected = sorted(original + rng.sample(available, 10))

    assert len(selected) == len(set(selected)) == 15

    indices[task] = selected
    digests[task] = identity(selected)

    print(f"PASS: {task:24s} 15 frozen examples")

manifest = {
    "version": 3,
    "source_kind": "attention_skip_8k_20tpp",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "settings": settings,
    "models": models,
    "total_celerity_repositories": 12,
    "excluded_models": [],
    "longbench_revision": old["longbench_revision"],
    "sample_indices": indices,
    "sample_id_digest": digests,
    "source_manifest": str(SOURCE),
}

atomic_json(OUT, manifest)

print("\nPASS: 12 models")
print(f"PASS: {sum(map(len, indices.values()))} evaluation examples")
print(f"PASS: Manifest written to {OUT}")
