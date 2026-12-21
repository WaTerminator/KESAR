"""Exercise verified local and portable OCR models with real network weights."""

import json
from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch
from PIL import Image

from kesar.artifacts.checkpoints import STAGE_SCHEMA, checkpoint_identity
from kesar.artifacts.predictions import read_predictions
from kesar.artifacts.serialization import configuration_digest, file_hash, write_json
from kesar.artifacts.weights import inspect_segmentation_source, read_object
from kesar.cli.ocr import main
from kesar.data.adapters import build_page_record
from kesar.data.manifests import write_pages
from kesar.data.vocabulary import read_vocabulary
from kesar.evaluation import evaluate_pages
from kesar.inference.bundles import ModelBundle, load_inference_bundle
from kesar.inference.config import INITIAL_DECODE, DecodeConfig, decode_record
from kesar.inference.export import _output_files, evaluate_manifest, write_predictions
from kesar.inference.portable import export_bundle, load_portable_bundle
from kesar.models.initialization import Initialization
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.types import LineAnnotation
from tests.test_frozen_weights import completed_segmentation


def recognition_run(tmp_path: Path) -> Path:
    """Create a legacy local pair, with the same weights retained at two T4 epochs."""
    parent, task = completed_segmentation(tmp_path, "custom")
    source = inspect_segmentation_source(parent, task)
    run = tmp_path / "b2_run"
    (run / "pretrained").mkdir(parents=True)
    directory = run / "T4_recognition"
    directory.mkdir()
    (run / "vocabulary.json").write_bytes((task / "vocabulary.json").read_bytes())
    vocab = read_vocabulary(run / "vocabulary.json")
    position = {"world_size": 1, "precision": "fp32", "steps": 1, "completed_epochs": 1}
    t3_pt = run / "pretrained/T3_structure.pt"
    torch.save(
        {
            "schema": 2,
            "identity": asdict(source.t3.identity),
            **position,
            "model_state": Segmenter(Initialization.RANDOM).state_dict(),
        },
        t3_pt,
    )
    source = replace(source, t3=replace(source.t3, checkpoint_sha256=file_hash(t3_pt)))
    limits = {"source": None, "target": None, "validation": None}
    data = configuration_digest({"files": source.data_files, "page_limits": limits})
    identity = asdict(checkpoint_identity("resnet34", vocab, data, "c_rec"))
    t4 = directory / "epoch-0002.pt"
    torch.save(
        {
            "schema": 2,
            "identity": identity,
            **position,
            "steps": 2,
            "completed_epochs": 2,
            "model_state": Recognizer(len(vocab.tokens), Initialization.RANDOM).state_dict(),
        },
        t4,
    )
    stage = {"identity": identity, "config": {"epochs": 2}, "best_epoch": 2}
    history = [{"epoch": i, "steps": i, "validation_score": -1 / i} for i in (1, 2)]
    progress = directory / "progress.json"
    artifact = directory / "artifact.json"
    write_json(progress, {**stage, "history": history})
    write_json(
        artifact,
        {**stage, "completed_epochs": 2, "best_checkpoint": t4.name, "best_validation_score": -0.5},
    )
    config = {
        "task": task.name,
        "abductive_recognition": stage["config"],
        "precision": "fp32",
        "page_limits": limits,
    }
    decode = {**asdict(INITIAL_DECODE), "short_side": 960}
    decode.pop("character_decoder")
    run_identity = {
        "schema": "reference-recognition-v2",
        "recipe": "B2",
        "config": config,
        "task": str(task),
        "world_size": 1,
        "decode": decode,
        "source_sha256": "original",
        "segmentation_source": asdict(source),
        "data_files": source.data_files,
    }

    write_json(run / "run.json", {"identity": run_identity})
    write_json(
        run / "verification.json",
        {
            "passed": True,
            "run_identity": run_identity,
            "source_sha256": "original",
        },
    )
    first = directory / "epoch-0001.pt"
    original = torch.load(t4, weights_only=True, mmap=True)
    torch.save({**original, **position}, first)
    return run


def add_checkpoint_index(run: Path) -> None:
    directory = run / "T4_recognition"
    progress = directory / "progress.json"
    artifact = directory / "artifact.json"
    first, t4 = (directory / "epoch-0001.pt", directory / "epoch-0002.pt")
    run_identity = read_object(run / "run.json")["identity"]
    run_identity["stage_schema"] = STAGE_SCHEMA
    index = {path.name: file_hash(path) for path in (first, t4)}
    write_json(
        progress, {**read_object(progress), "stage_schema": STAGE_SCHEMA, "checkpoints": index}
    )
    write_json(
        artifact,
        {
            **read_object(artifact),
            "stage_schema": STAGE_SCHEMA,
            "best_checkpoint_sha256": index[t4.name],
            "progress_sha256": file_hash(progress),
        },
    )
    write_json(run / "run.json", {"identity": run_identity})
    write_json(
        run / "verification.json",
        {
            **read_object(run / "verification.json"),
            "run_identity": run_identity,
            "stage_artifacts": {"T4_recognition": file_hash(artifact)},
        },
    )


def test_verified_run_rejects_replaced_checkpoint_and_missing_evidence(tmp_path: Path) -> None:
    run = recognition_run(tmp_path)
    directory = run / "T4_recognition"
    first, t4 = (directory / "epoch-0001.pt", directory / "epoch-0002.pt")
    cpu = torch.device("cpu")
    bundle, loaded_decode = load_inference_bundle(run, cpu)
    assert loaded_decode.short_side == 960
    assert not bundle.origin.checkpoint_indexed
    assert bundle.vocabulary == read_vocabulary(run / "vocabulary.json")
    saved = t4.rename(directory / "saved.pt")
    t4.symlink_to(first.name)
    with pytest.raises(ValueError, match="expected 2, found 1"):
        load_inference_bundle(run, cpu)
    t4.unlink()
    saved.rename(t4)
    add_checkpoint_index(run)
    assert load_inference_bundle(run, cpu)[0].vocabulary == bundle.vocabulary
    progress = directory / "progress.json"
    index = read_object(progress)["checkpoints"]
    with t4.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="content changed"):
        load_inference_bundle(run, cpu)
    write_json(progress, {**read_object(progress), "checkpoints": {t4.name: index[t4.name]}})
    with pytest.raises(ValueError, match="index differs"):
        load_inference_bundle(run, cpu)


@pytest.fixture(scope="module")
def deployed(tmp_path_factory: pytest.TempPathFactory) -> tuple[ModelBundle, DecodeConfig, Path]:
    root = tmp_path_factory.mktemp("deployed")
    run = recognition_run(root)
    add_checkpoint_index(run)
    profile = root / "profile.json"
    decode = replace(INITIAL_DECODE, short_side=96)
    spec = {
        "schema": "segmentation-inference-v1",
        "task": "custom",
        "decode": decode_record(decode),
    }
    write_json(profile, spec)
    output = root / "exported"
    main(["export", "--run", str(run), "--output", str(output), "--profile", str(profile)])
    assert {path.name for path in output.iterdir()} == {
        "manifest.json",
        "vocabulary.json",
        "weights.pt",
    }
    assert str(root) not in (output / "manifest.json").read_text()
    payload = torch.load(output / "weights.pt", weights_only=True, mmap=True)
    assert payload.keys() == {"metadata_sha256", "segmenter", "recognizer"}
    source, recorded = load_inference_bundle(run, torch.device("cpu"))
    assert recorded.short_side == 960
    for name, model in (("segmenter", source.segmenter), ("recognizer", source.recognizer)):
        assert payload[name].keys() == model.state_dict().keys()
        for key, tensor in model.state_dict().items():
            assert torch.equal(tensor, payload[name][key])
    # The original paths become inaccessible before the deployed copy is opened.
    run.rename(root / "archived")
    moved = output.rename(root / "moved")
    bundle, effective = load_portable_bundle(moved, torch.device("cpu"))
    assert effective == decode and source.origin == bundle.origin
    assert bundle.origin.recognizer.epoch == 2 and bundle.origin.checkpoint_indexed
    return bundle, effective, moved


def test_portable_cli_and_scoring_without_training_files(
    deployed: tuple[ModelBundle, DecodeConfig, Path], tmp_path: Path
) -> None:
    bundle, decode, directory = deployed
    image = tmp_path / "image.png"
    Image.new("RGB", (96, 96), color="white").save(image)
    page = build_page_record(
        image,
        "custom",
        "val",
        True,
        (LineAnnotation("1", ((2, 2), (70, 2), (70, 80), (2, 80)), "甲", None),),
        (),
    )
    manifest = tmp_path / "val.jsonl"
    write_pages(manifest, (page,))
    output = tmp_path / "predictions.jsonl"
    cli = ["--bundle", str(directory), "--device", "cpu"]
    main(["predict", *cli, "--images", str(image), "--output", str(output)])
    prediction = read_predictions(output)[0]
    assert prediction.page_id == image.name
    assert read_object(tmp_path / "predictions.jsonl.manifest.json")[
        "predictions_sha256"
    ] == file_hash(output)
    metrics = tmp_path / "metrics.json"
    main(["evaluate", *cli, "--manifest", str(manifest), "--output", str(metrics)])
    saved = tmp_path / "metrics.json.predictions.jsonl"
    assert read_predictions(saved) == (replace(prediction, page_id=page.page_id),)
    assert evaluate_pages((page,), read_predictions(saved), 0.5) == read_object(metrics)
    report = json.loads((tmp_path / "metrics.json.manifest.json").read_text())
    assert report["split"] == "val" and report["datasets"] == ["custom"]
    assert report["manifest_sha256"] == file_hash(manifest)
    assert report["predictions_sha256"] == file_hash(saved)
    assert report["metrics_sha256"] == file_hash(metrics)
    assert report["model"]["recorded_decode"]["short_side"] == 960
    assert report["decode"] == decode_record(decode)
    assert report["model"]["run_identity_sha256"] == bundle.origin.run_identity_sha256
    assert report["inputs"][0]["pixel_sha256"] == page.pixel_sha256
    with pytest.raises(FileExistsError):
        export_bundle(tmp_path / "no-source", directory, None)
    collision = tmp_path / "existing.manifest.json"
    collision.write_text("retained")
    with pytest.raises(FileExistsError):
        write_predictions((image,), bundle, torch.device("cpu"), tmp_path / "existing", decode)
    assert not (tmp_path / "existing").exists() and collision.read_text() == "retained"


def test_reject_unscorable_or_changed_input_before_publishing(
    deployed: tuple[ModelBundle, DecodeConfig, Path], tmp_path: Path
) -> None:
    bundle, decode, directory = deployed
    image = tmp_path / "input.png"
    Image.new("RGB", (96, 96), color="white").save(image)
    line = LineAnnotation("a", ((2, 2), (30, 2), (30, 80), (2, 80)), "甲", None)
    page = build_page_record(image, "custom", "val", True, (line,), ())
    output = tmp_path / "score"
    cpu = torch.device("cpu")
    for i, (pages, message) in enumerate(
        (
            ((), "one nonempty"),
            ((page, replace(page, split="test", page_id="other")), "one nonempty"),
            ((page, page), "unique"),
            ((replace(page, dataset=""),), "dataset name"),
            ((page, replace(page, page_id="duplicate")), "unique pixel"),
            ((replace(page, annotated=False),), "without annotations"),
            ((replace(page, lines=()),), "usable reference"),
            ((replace(page, width=103),), "image or dimensions changed"),
            ((replace(page, pixel_sha256="0" * 64),), "image or dimensions changed"),
            ((replace(page, image_sha256="0" * 64),), "image or dimensions changed"),
        )
    ):
        path = tmp_path / f"invalid-{i}.jsonl"
        write_pages(path, pages)
        with pytest.raises(ValueError, match=message):
            evaluate_manifest(path, bundle, cpu, output, decode)
    wrong = tmp_path / "wrong.json"
    write_json(
        wrong,
        {"schema": "segmentation-inference-v1", "task": "wrong", "decode": decode_record(decode)},
    )
    with pytest.raises(ValueError, match="schema/task differs"):
        main(
            [
                "predict",
                "--device",
                "cpu",
                "--images",
                str(image),
                "--output",
                str(output),
                "--bundle",
                str(directory),
                "--profile",
                str(wrong),
            ]
        )
    assert not tuple(tmp_path.glob("score*"))


def test_portable_loader_binds_both_directions(
    deployed: tuple[ModelBundle, DecodeConfig, Path], tmp_path: Path
) -> None:
    _, _, directory = deployed
    cpu = torch.device("cpu")
    for name in ("weights.pt", "vocabulary.json"):
        (tmp_path / name).symlink_to(directory / name)
    manifest = tmp_path / "manifest.json"
    record = json.loads((directory / "manifest.json").read_text())
    write_json(manifest, {**record, "unexpected": True})
    with pytest.raises(ValueError, match="manifest fields"):
        load_portable_bundle(tmp_path, cpu)
    write_json(manifest, {**record, "vocabulary_file_sha256": "0" * 64})
    with pytest.raises(ValueError, match="vocabulary changed"):
        load_portable_bundle(tmp_path, cpu)
    write_json(manifest, {**record, "weights_sha256": "0" * 64})
    with pytest.raises(ValueError, match="weight file changed"):
        load_portable_bundle(tmp_path, cpu)
    record["metadata"]["model"]["task"] = ""
    write_json(manifest, record)
    with pytest.raises(ValueError, match="portable model task"):
        load_portable_bundle(tmp_path, cpu)
    record["metadata"]["model"]["task"] = "custom"
    record["metadata"]["model"]["recognizer"]["epoch"] = 1
    write_json(manifest, record)
    with pytest.raises(ValueError, match="metadata differ"):
        load_portable_bundle(tmp_path, cpu)
    record["metadata"]["model"]["preprocessing_version"] = "other"
    write_json(manifest, record)
    with pytest.raises(ValueError, match="preprocessing version"):
        load_portable_bundle(tmp_path, cpu)


def test_publication_collision_preserves_concurrent_output_and_rolls_back_own_files(
    tmp_path: Path,
) -> None:
    score = tmp_path / "score"
    proof = tmp_path / "proof"
    with pytest.raises(FileExistsError):
        with _output_files(score, proof) as (metrics, metadata):
            metrics.write_text("ours")
            metadata.write_text("ours")
            score.write_text("concurrent")
    assert score.read_text() == "concurrent" and not proof.exists()
