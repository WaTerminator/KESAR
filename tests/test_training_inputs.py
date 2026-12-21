"""Verify split, vocabulary and cache integrity on a real miniature corpus."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from kesar.artifacts.serialization import file_hash, write_json
from kesar.data.characters import character_set
from kesar.data.custom import prepare_custom_task
from kesar.data.tasks import (
    OFFICIAL_PROTOCOL,
    checked_data_files,
    read_training_data,
    training_data_identity,
)
from kesar.data.vocabulary import Vocabulary
from kesar.runtime.distributed import DistributedContext
from kesar.training.config import PageLimits
from kesar.training.inputs import initialize_run, load_training_inputs, training_pages
from kesar.training.stages import shared_character_cache

CPU = DistributedContext(0, 1, torch.device("cpu"))
ALL = PageLimits(None, None, None)


@pytest.fixture()
def task(tmp_path: Path) -> Path:
    source = tmp_path / "source.jsonl"
    target = tmp_path / "target.jsonl"
    for name, path, tokens in (("TKH", source, "甲外"), ("MTH", target, "乙丙丁")):
        with path.open("w") as stream:
            for split, token in zip(("train", "val", "test"), tokens):
                image = tmp_path / f"{token}.png"
                Image.new("RGB", (24, 24), color=ord(token)).save(image)
                row: dict[str, object] = {"image": image.name, "dataset": name, "split": split}
                if name == "TKH":
                    row["characters"] = [{"box": [2, 2, 19, 19], "token": token}]
                else:
                    row["lines"] = [{"points": [2, 2, 22, 2, 22, 22, 2, 22], "text": token}]
                stream.write(json.dumps(row) + "\n")
    prepare_custom_task("mth", source, target, tmp_path)
    return tmp_path / "mth"


def _legacy_manifest(task: Path) -> dict[str, object]:
    path = task / "manifest.json"
    record = json.loads(path.read_text())
    del record["partition_schema"], record["partition_sha256"]
    write_json(path, record)
    return record


def test_source_only_reads_training_vocabulary_without_target_images(task: Path) -> None:
    for token in "乙丙丁":
        (task.parent / f"{token}.png").unlink()
    data = read_training_data(task)
    assert set(data.vocabulary.tokens) == {"甲", "乙"}
    source = training_pages(data, ALL, CPU, "source_recognition")
    assert source.source_train and not source.target_train and not source.target_val
    val = character_set(source.source_val, (), source.vocabulary, task.parent / "val", 96)
    assert val.labels.tolist() == [-1]
    with pytest.raises(ValueError, match="source_val lines"):
        training_pages(data, ALL, CPU, "segmentation")
    with pytest.raises(FileNotFoundError, match="乙.png"):
        training_pages(data, ALL, CPU, "recognition")


def test_resume_checks_run_and_copied_vocabulary_before_scanning(task: Path) -> None:
    run = task.parent / "training"
    identity = training_data_identity(task)
    initialize_run(task, run, identity)
    assert load_training_inputs(task, run, identity) == read_training_data(task)
    with pytest.raises(ValueError, match="configuration"):
        load_training_inputs(task, run, {**identity, "world_size": 99})
    (run / "vocabulary.json").write_text("{}")
    with pytest.raises(ValueError, match="Run vocabulary changed"):
        load_training_inputs(task, run, identity)


def test_revalidate_active_subset_and_image_hashes(task: Path) -> None:
    data = read_training_data(task)
    first = replace(data.target_train[0], lines=())
    subset = replace(data, target_train=(first, *data.target_train))
    with pytest.raises(ValueError, match="no usable line"):
        training_pages(subset, PageLimits(None, 1, None), CPU, "recognition")
    Path(data.source_train[0].image_path).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Image changed"):
        training_pages(data, ALL, CPU, "source_recognition")


def test_new_manifests_bind_every_file_and_official_root_separately(task: Path) -> None:
    with pytest.raises(ValueError, match="manifest changed"):
        checked_data_files(task / "missing", {"preparation_sha256": None})
    path = task / "manifest.json"
    report = json.loads(path.read_text())
    assert len(report["partition_sha256"]) == 7
    path.unlink()
    root = task.parent / "manifest.json"
    write_json(root, {"protocol": OFFICIAL_PROTOCOL, "tasks": {"mth": report}})
    identity = training_data_identity(task)
    assert identity["preparation_sha256"] == file_hash(root)
    assert "manifest.json" not in identity["data_files"]
    assert read_training_data(task).source_train[0].dataset == "TKH"
    with (task / "target_test.jsonl").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="partition files"):
        read_training_data(task)
    with root.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="manifest changed"):
        checked_data_files(task, identity)


@pytest.mark.parametrize(
    ("partition", "field", "value", "message"),
    [
        ("source_val", "characters", [], "character-annotated"),
        ("target_val", "split", "train", "wrong page split"),
        (
            "target_train",
            "characters",
            [{"token": "乙", "box": {"x0": 1, "y0": 1, "x1": 2, "y1": 2}}],
            "without character truth",
        ),
        ("target_test", "page_id", "TKH/甲.png", "duplicate or empty page_id"),
        ("target_test", "pixel_sha256", None, "Duplicate image pixels"),
        ("source_train", "width", 24.5, "positive integer"),
    ],
)
def test_historical_manifests_still_require_valid_partitions(
    task: Path, partition: str, field: str, value: object, message: str
) -> None:
    _legacy_manifest(task)
    assert read_training_data(task).target_val[0].lines[0].text == "丙"
    path = task / f"{partition}.jsonl"
    page = json.loads(path.read_text())
    page[field] = (
        value if value is not None else json.loads((task / "source_train.jsonl").read_text())[field]
    )
    path.write_text(json.dumps(page) + "\n")
    with pytest.raises(ValueError, match=message):
        read_training_data(task)


def test_self_consistent_vocabulary_with_validation_token_is_rejected(task: Path) -> None:
    report = _legacy_manifest(task)
    vocabulary = Vocabulary(tuple(sorted("甲乙丙")))
    write_json(task / "vocabulary.json", {"tokens": vocabulary.tokens, "sha256": vocabulary.digest})
    report.update(vocabulary_sha256=vocabulary.digest, vocabulary_size=3)
    write_json(task / "manifest.json", report)
    with pytest.raises(ValueError, match="source_train .* target_train only"):
        read_training_data(task)


def test_cache_checks_metadata_labels_and_crops(task: Path) -> None:
    data = read_training_data(task)
    cache = task.parent / "cache"

    def load() -> None:
        shared_character_cache(data.source_train, (), data.vocabulary, cache, CPU)

    first = shared_character_cache(data.source_train, (), data.vocabulary, cache, CPU)
    assert Path(first.crops.filename) == cache / "crops.npy"
    assert Path(first.labels.filename) == cache / "labels.npy"
    record = first.record
    del first
    load()
    manifest = cache / "artifact.json"
    write_json(manifest, {"samples": 1, "size": 96, "provenance_sha256": record.provenance_sha256})
    with pytest.raises(ValueError, match="Rebuild"):
        load()
    write_json(manifest, asdict(record))
    crops = cache / "crops.npy"
    original = crops.read_bytes()
    crops.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="contents changed"):
        load()
    crops.write_bytes(original)
    labels = cache / "labels.npy"
    np.save(labels, np.array([data.vocabulary.indices["乙"]], dtype=np.int64))
    with pytest.raises(ValueError, match="contents changed"):
        load()
    write_json(manifest, asdict(replace(record, labels_sha256=file_hash(labels))))
    with pytest.raises(ValueError, match="disagree with supervision"):
        load()
    np.save(labels, np.array([data.vocabulary.indices["甲"]], dtype=np.int32))
    write_json(manifest, asdict(replace(record, labels_sha256=file_hash(labels))))
    with pytest.raises(ValueError, match="dtype mismatch"):
        load()
    labels.unlink()
    with pytest.raises(ValueError, match="incomplete"):
        load()
