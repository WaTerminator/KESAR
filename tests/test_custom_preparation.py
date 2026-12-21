"""Custom corpus preparation and explicit SKE epoch selection."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from kesar.artifacts.selection import EXPLICIT_EPOCH_POLICY, inspect_epoch_segmentation_source
from kesar.artifacts.serialization import file_hash, write_json
from kesar.cli import main
from kesar.data.augmentation import SegmentationAugmentation
from kesar.data.characters import character_set
from kesar.data.custom import prepare_custom_task
from kesar.data.datasets import source_records, target_records
from kesar.data.manifests import read_pages
from kesar.data.quadrilateral_records import submitted_source_records
from kesar.data.vocabulary import read_vocabulary
from kesar.inference.config import read_profile
from kesar.inference.scores import PageScores
from kesar.training.config import read_reference_config
from kesar.training.rectified_pseudo import rectified_structure_pseudo
from tests.test_frozen_weights import completed_segmentation


def _make_distinct_image(path: Path, value: int) -> None:
    pixels = np.full((64, 48, 3), 240, dtype=np.uint8)
    pixels[10:22, 12:28] = value
    pixels[34:46, 12:28] = (value + 37) % 200
    Image.fromarray(pixels).save(path)


def test_prepare_custom_task_builds_isolated_manifests_and_feeds_kesar_records(
    tmp_path: Path,
) -> None:
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    for idx in range(4):
        _make_distinct_image(raw / "images" / f"src_{idx}.png", 10 + idx * 20)
        _make_distinct_image(raw / "images" / f"tgt_{idx}.png", 90 + idx * 20)
    _make_distinct_image(raw / "images" / "test_unlabeled.png", 185)

    source_jsonl = raw / "source.jsonl"
    source_rows = [
        {
            "image": f"images/src_{idx}.png",
            "lines": [{"polygon": [[8, 6], [36, 6], [36, 56], [8, 56]], "text": "天地"}],
            "characters": [
                {"box": [10, 8, 32, 26], "token": "天"},
                {"box": [10, 32, 32, 50], "token": "地"},
            ],
        }
        for idx in range(4)
    ]
    source_jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in source_rows))

    target_jsonl = raw / "target.jsonl"
    target_rows = [
        {
            "image": f"images/tgt_{idx}.png",
            "lines": [{"points": [8, 6, 36, 6, 36, 56, 8, 56], "transcription": "天玄"}],
        }
        for idx in range(4)
    ]
    target_jsonl.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in target_rows))

    test_jsonl = raw / "target_test.jsonl"
    test_jsonl.write_text(json.dumps({"image": "images/test_unlabeled.png", "annotated": False}))

    prepared = tmp_path / "prepared"
    main(
        [
            "prepare-custom",
            "--task",
            "custom_dunhuang",
            "--source",
            str(source_jsonl),
            "--target",
            str(target_jsonl),
            "--target-test",
            str(test_jsonl),
            "--validation-fraction",
            "0.25",
            "--output",
            str(prepared),
        ]
    )

    task_dir = prepared / "custom_dunhuang"
    report = json.loads((task_dir / "manifest.json").read_text())
    assert report["counts"] == {
        "source_train": 3,
        "source_val": 1,
        "source_test": 0,
        "target_train": 3,
        "target_val": 1,
        "target_test": 1,
    }
    assert report["target_test_has_annotations"] is False

    vocabulary = read_vocabulary(task_dir / "vocabulary.json")
    assert set(vocabulary.tokens) == {"天", "地", "玄"}

    src_train = read_pages(task_dir / "source_train.jsonl")
    tgt_train = read_pages(task_dir / "target_train.jsonl")
    assert len(source_records(src_train, SegmentationAugmentation.SOURCE_PRETRAINING)) == 3
    assert len(submitted_source_records(src_train)) == 3
    crops = character_set(src_train, (), vocabulary, tmp_path / "src_cache", 96)
    assert len(crops.labels) == 6

    scores = PageScores(np.zeros((2, 32, 24), dtype=np.float32), 48, 64, 2.0)
    pseudo = tuple(
        rectified_structure_pseudo(
            page, np.asarray(Image.open(page.image_path)), scores, vocabulary
        )
        for page in tgt_train
    )
    assert len(target_records(tgt_train, pseudo)) == 3

    default_cfg = read_reference_config(Path("configs/default.json"))
    custom_cfg = replace(default_cfg, task="custom_dunhuang")
    assert custom_cfg.task == "custom_dunhuang"

    default_profile = json.loads(Path("configs/inference/default.json").read_text())
    custom_profile = tmp_path / "profile.json"
    write_json(custom_profile, {**default_profile, "task": "custom_dunhuang"})
    assert read_profile(custom_profile, "custom_dunhuang").task == "custom_dunhuang"


def test_prepare_custom_task_enforces_target_line_only_and_pixel_isolation(
    tmp_path: Path,
) -> None:
    _make_distinct_image(tmp_path / "src0.png", 20)
    _make_distinct_image(tmp_path / "src1.png", 40)
    _make_distinct_image(tmp_path / "tgt0.png", 60)
    _make_distinct_image(tmp_path / "tgt1.png", 80)

    src = tmp_path / "src.jsonl"
    src.write_text(
        "\n".join(
            json.dumps(
                {
                    "image": f"src{idx}.png",
                    "lines": [{"polygon": [[4, 4], [20, 4], [20, 40], [4, 40]], "text": "甲"}],
                    "characters": [{"box": [5, 6, 18, 22], "token": "甲"}],
                },
                ensure_ascii=False,
            )
            for idx in (0, 1)
        )
    )
    tgt_with_chars = tmp_path / "tgt_bad.jsonl"
    tgt_with_chars.write_text(
        "\n".join(
            json.dumps(
                {
                    "image": f"tgt{idx}.png",
                    "lines": [{"polygon": [[4, 4], [20, 4], [20, 40], [4, 40]], "text": "甲"}],
                    "characters": [{"box": [5, 6, 18, 22], "token": "甲"}],
                },
                ensure_ascii=False,
            )
            for idx in (0, 1)
        )
    )
    with pytest.raises(ValueError, match="without character truth"):
        prepare_custom_task("bad", src, tgt_with_chars, tmp_path / "out1", validation_fraction=0.5)

    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n".join(json.dumps({"image": f"tgt{i}.png"}) for i in (0, 1)))
    with pytest.raises(ValueError, match="no usable line supervision"):
        prepare_custom_task("empty", src, empty, tmp_path / "out-empty", validation_fraction=0.5)

    with Image.open(tmp_path / "src0.png") as image:
        image.save(tmp_path / "tgt_copy.bmp")
    assert file_hash(tmp_path / "src0.png") != file_hash(tmp_path / "tgt_copy.bmp")
    tgt_dup = tmp_path / "tgt_dup.jsonl"
    tgt_dup.write_text(
        "\n".join(
            json.dumps(
                {
                    "image": name,
                    "lines": [{"polygon": [[4, 4], [20, 4], [20, 40], [4, 40]], "text": "甲"}],
                },
                ensure_ascii=False,
            )
            for name in ("tgt_copy.bmp", "tgt1.png")
        )
    )
    with pytest.raises(ValueError, match="Duplicate image pixels"):
        prepare_custom_task("dup", src, tgt_dup, tmp_path / "out2", validation_fraction=0.5)


def test_explicit_epoch_selection(tmp_path: Path) -> None:

    parent, task = completed_segmentation(tmp_path, "custom_task")
    t3_dir = parent / "T3_structure"
    progress = json.loads((t3_dir / "progress.json").read_text())
    artifact = json.loads((t3_dir / "artifact.json").read_text())
    run_doc = json.loads((parent / "run.json").read_text())
    run_doc["identity"]["config"]["structure"]["parameter_averaging"] = "submitted_parameter_ema_v1"
    progress["config"] = run_doc["identity"]["config"]["structure"]
    artifact["config"] = run_doc["identity"]["config"]["structure"]
    write_json(parent / "run.json", run_doc)
    ver = json.loads((parent / "verification.json").read_text())
    write_json(parent / "verification.json", {**ver, "run_identity": run_doc["identity"]})
    deliv = json.loads((parent / "delivery/verification.json").read_text())
    write_json(
        parent / "delivery/verification.json",
        {**deliv, "run_verification_sha256": file_hash(parent / "verification.json")},
    )
    write_json(t3_dir / "progress.json", progress)
    write_json(t3_dir / "artifact.json", artifact)

    base_payload = torch.load(t3_dir / "epoch-0001.pt", weights_only=True)
    for ep, steps in ((1, 1), (2, 2)):
        torch.save(
            {
                **base_payload,
                "schema": 3,
                "completed_epochs": ep,
                "steps": steps,
                "student_state": base_payload["model_state"],
                "parameter_average": {
                    "schema": 1,
                    "decay": 0.999,
                    "updates": steps,
                    "names": ["weight"],
                    "shadow": [base_payload["model_state"]["weight"]],
                },
                "inference_parameters": "ema_with_student_buffers",
                "teacher_parameters": "student",
            },
            t3_dir / f"epoch-{ep:04d}.pt",
        )

    selected = inspect_epoch_segmentation_source(parent, task, 2)
    assert selected.t3.best_epoch == 2
    assert selected.selection is not None and selected.selection.policy == EXPLICIT_EPOCH_POLICY
    with pytest.raises(ValueError, match="outside completed history"):
        inspect_epoch_segmentation_source(parent, task, 3)


def test_all_repository_configs_and_inference_profiles_parse_cleanly() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    top_level = sorted(root.glob("*.json"))
    inference = sorted((root / "inference").glob("*.json"))
    assert len(top_level) == 7
    assert len(inference) == 4
    for config_path in top_level:
        parsed = read_reference_config(config_path)
        assert parsed.task
    for profile_path in inference:
        profile = read_profile(profile_path)
        assert profile.task
