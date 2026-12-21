import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest

from kesar.artifacts.serialization import file_hash
from kesar.experiments.study import PREFIX_STAGES, import_prefix, shared_prefix_length
from kesar.reasoning.matching import MatchingObjective
from kesar.training.config import read_reference_config
from kesar.training.pipeline import reference_identity
from kesar.training.recipes import Recipe


def test_ablation_prefix_stops_before_the_first_differing_mechanism() -> None:
    assert shared_prefix_length(Recipe.B3, Recipe.B2) == 4
    assert shared_prefix_length(Recipe.B3, Recipe.B1) == 3
    assert shared_prefix_length(Recipe.B3, Recipe.B0) == 2
    assert shared_prefix_length(Recipe.B1, Recipe.B2) == 3


def test_shared_weak_prefix_imports_verified_supervision_and_rejects_tampering(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "parent"
    parent.mkdir()
    settings = read_reference_config(Path("configs/mth-smoke.json"))
    config = asdict(settings)
    identity = reference_identity(tmp_path / "task", settings, Recipe.B3, 4)
    (parent / "run.json").write_text(json.dumps({"identity": identity}))
    (parent / "verification.json").write_text(
        json.dumps({"passed": True, "run_identity": identity})
    )
    (parent / "vocabulary.json").write_text("{}")
    for name, key in PREFIX_STAGES:
        directory = parent / name
        directory.mkdir()
        count = config[key]["epochs"]
        progress = {"history": [{}] * count, "config": config[key], "identity": {"stage": name}}
        (directory / "progress.json").write_text(json.dumps(progress))
        (directory / "artifact.json").write_text(
            json.dumps(
                {
                    "completed_epochs": count,
                    "best_checkpoint": "epoch-0001.pt",
                    "identity": progress["identity"],
                }
            )
        )
        for epoch in (1, count):
            (directory / f"epoch-{epoch:04d}.pt").write_bytes(
                f"immutable checkpoint {name} {epoch}".encode()
            )
        if name.startswith(("T3", "T4")):
            for epoch in range(1, count + 1):
                snapshot = parent / "pseudo" / name[:2] / f"epoch-{epoch:04d}"
                snapshot.mkdir(parents=True)
                (snapshot / "records.jsonl").write_text('{"fixture": true}\n')
                (snapshot / "artifact.json").write_text(
                    json.dumps({"records_sha256": file_hash(snapshot / "records.jsonl")})
                )
    caches = ("source_train", "source_val", "T4/epoch-0001", "T4/epoch-0002")
    for name in caches:
        directory = parent / "cache" / name
        directory.mkdir(parents=True)
        for filename in ("artifact.json", "crops.npy", "labels.npy"):
            (directory / filename).write_bytes(b"cache fixture")
    expected = reference_identity(tmp_path / "task", settings, Recipe.B2, 4)
    changed = replace(settings, abm_objective=MatchingObjective.ANCHORS)
    with pytest.raises(ValueError, match="teacher or loss"):
        import_prefix(
            parent,
            tmp_path / "mismatch",
            reference_identity(tmp_path / "task", changed, Recipe.B2, 4),
            4,
        )
    with pytest.raises(ValueError, match="preparation_sha256"):
        import_prefix(
            parent, tmp_path / "changed", {**expected, "preparation_sha256": "changed"}, 4
        )
    destination = tmp_path / "child"
    import_prefix(parent, destination, expected, 4)
    import_prefix(parent, destination, expected, 4)
    assert not (destination / "verification.json").exists()
    provenance = json.loads((destination / "pretrained.json").read_text())
    assert provenance["stages"] == [name for name, _ in PREFIX_STAGES]
    assert (destination / "pseudo/T3/epoch-0002/records.jsonl").read_bytes() == (
        parent / "pseudo/T3/epoch-0002/records.jsonl"
    ).read_bytes()
    assert (destination / "cache/T4/epoch-0002/crops.npy").exists()
    with pytest.raises(ValueError, match="mechanism"):
        import_prefix(parent, tmp_path / "invalid", {**identity, "recipe": "B1"}, 4)
    (destination / "pseudo/T3/epoch-0002/records.jsonl").write_text("changed child")
    with pytest.raises(ValueError, match="file differs"):
        import_prefix(parent, destination, expected, 4)
    assert "changed" not in (parent / "pseudo/T3/epoch-0002/records.jsonl").read_text()
