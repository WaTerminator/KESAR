"""Preflight the shipped workflows without launching a training study."""

from dataclasses import replace
from pathlib import Path

import pytest

from examples.mini_corpus import generate
from kesar.artifacts.weights import inspect_recognition_source, inspect_segmentation_source
from kesar.data.custom import prepare_custom_task
from kesar.data.tasks import read_training_data
from kesar.experiments import recognition, segmentation
from kesar.experiments.execution import Execution, benchmark_config
from kesar.experiments.study import expected_identity
from kesar.inference.config import INITIAL_DECODE, read_profile
from kesar.training.config import OSRScope, read_reference_config
from kesar.training.pipeline import reference_identity
from kesar.training.recipes import Recipe
from kesar.training.recognition import run_identity as recognition_identity
from kesar.training.recognition import target_supervision
from kesar.training.segmentation import run_identity as segmentation_identity
from kesar.training.source_recognition import source_run_identity, source_smoke_config
from kesar.training.validation import require_matching_smoke
from tests.test_frozen_weights import completed_recognition


@pytest.mark.parametrize("path", sorted(Path("configs").glob("*.json")), ids=lambda path: path.stem)
def test_preset_workflow_matrix(path: Path, tmp_path: Path) -> None:
    config = read_reference_config(path)
    parent, run, task, fixture = completed_recognition(tmp_path, config.task)
    source = inspect_segmentation_source(run, task)
    t2 = inspect_recognition_source(parent, task)
    profile = "default" if config.task == "custom" else config.task
    decode = read_profile(Path(f"configs/inference/{profile}.json"), task.name).decode
    segment = segmentation_identity(task, config, 4)
    assert segment["active_stages"]["structure"]["teacher"]["stage"] == "ske"
    # The fixture is a delivered two-epoch parent. A formal B2 must match it.
    b2_config = replace(config, recognition=fixture.recognition)
    for recipe in Recipe:
        planned = reference_identity(task, config, recipe, 4)
        assert expected_identity(task, path, recipe, 4) == planned
        teacher = planned["active_stages"]["abductive_recognition"]["teacher"]
        assert teacher["anchor_distance"] == (1 if recipe in (Recipe.B0, Recipe.B1) else 4)
        if recipe in (Recipe.B1, Recipe.B2):
            staged = recognition_identity(
                task,
                config if recipe == Recipe.B1 else b2_config,
                source,
                decode,
                4,
                recipe,
                None if recipe == Recipe.B1 else t2,
            )
            assert staged["active_stages"]["abductive_recognition"]["teacher"] == teacher
    if config.page_limits.target is not None:
        with pytest.raises(ValueError, match="target limit"):
            source_smoke_config(config, 16, 2)
        return
    with pytest.raises(ValueError, match="--source-pages"):
        source_smoke_config(config, None, None)
    smoke = source_smoke_config(config, 16, 2)
    assert smoke.recognition == config.recognition and smoke.page_limits.target is None
    assert source_smoke_config(smoke, None, None) == smoke
    expected = source_run_identity(task, config, 4)
    require_matching_smoke(source_run_identity(task, smoke, 4), expected)
    reduced = replace(smoke, recognition=replace(smoke.recognition, global_batch=128))
    with pytest.raises(ValueError, match="global_batch"):
        require_matching_smoke(source_run_identity(task, reduced, 4), expected)


def test_osr_scope_binds_only_active_smoke_teachers(tmp_path: Path) -> None:
    smoke = read_reference_config(Path("configs/mth-smoke.json"))
    assert smoke.osr_scope == OSRScope.ALL_LINES
    full = replace(
        read_reference_config(Path("configs/mth.json")), osr_scope=OSRScope.COUNT_MISMATCH
    )
    task = tmp_path / full.task
    require_matching_smoke(
        reference_identity(task, smoke, Recipe.B2, 4), reference_identity(task, full, Recipe.B2, 4)
    )
    formal = reference_identity(task, full, Recipe.B3, 4)
    with pytest.raises(ValueError, match="joint_rounds"):
        replace(full, joint_rounds=0)
    with pytest.raises(ValueError, match="joint_rounds"):
        require_matching_smoke(
            formal,
            reference_identity(
                task, replace(full, joint_rounds=full.joint_rounds + 1), Recipe.B3, 4
            ),
        )
    with pytest.raises(ValueError, match="active_stages"):
        require_matching_smoke(reference_identity(task, smoke, Recipe.B3, 4), formal)
    matched = reference_identity(task, replace(smoke, osr_scope=full.osr_scope), Recipe.B3, 4)
    require_matching_smoke(matched, formal)
    other_scale = replace(INITIAL_DECODE, segmentation_teacher_short_side=96)
    with pytest.raises(ValueError, match="decode"):
        require_matching_smoke(
            matched, reference_identity(task, full, Recipe.B3, 4, decode=other_scale)
        )


@pytest.mark.parametrize("name", ("mth", "gbachd", "gbachd-longtail"))
def test_smoke_and_formal_configs_bind_active_stages(name: str, tmp_path: Path) -> None:
    smoke = read_reference_config(Path(f"configs/{name}-smoke.json"))
    full = read_reference_config(Path(f"configs/{name}.json"))
    if full.task == "gbachd":
        assert smoke.structure.learning_rate == full.structure.learning_rate == 3e-4
        expected_minimum = 70000 if name == "gbachd-longtail" else 50000
        assert full.structure.target_region_minimum_negatives == expected_minimum
    task = tmp_path / full.task
    for recipe in Recipe:
        require_matching_smoke(
            reference_identity(task, smoke, recipe, 4), reference_identity(task, full, recipe, 4)
        )
    altered = reference_identity(task, smoke, Recipe.B2, 4)
    altered["config"]["recognition_logit_adjustment"] = 0.03
    with pytest.raises(ValueError, match="effective teacher or loss"):
        require_matching_smoke(altered, reference_identity(task, full, Recipe.B2, 4))
    formal = segmentation_identity(task, full, 4)
    candidate = segmentation_identity(task, smoke, 4)
    require_matching_smoke(candidate, formal)
    for key, value in (("world_size", 2), ("data_files", {"other": "bad"})):
        with pytest.raises(ValueError, match=key):
            require_matching_smoke({**candidate, key: value}, formal)
    changed = replace(smoke, structure=replace(smoke.structure, learning_rate=0.017))
    with pytest.raises(ValueError, match="learning_rate"):
        require_matching_smoke(segmentation_identity(task, changed, 4), formal)
    # Inactive settings cannot break source-only or segmentation plans.
    bad = replace(full, abductive_recognition=replace(full.abductive_recognition, global_batch=3))
    segmentation_identity(task, bad, 4)
    source_run_identity(task, bad, 4)
    with pytest.raises(ValueError, match="Global batch"):
        reference_identity(task, bad, Recipe.B2, 4)


def test_study_plans_use_shipped_presets(tmp_path: Path) -> None:
    root = Path.cwd()
    execution = Execution(root, tmp_path / "study", (0, 1))
    baselines = (tmp_path / "mth", tmp_path / "gbachd")
    for task, baseline in zip(("mth", "gbachd"), baselines, strict=True):
        parent, segmentation_run, _, _ = completed_recognition(tmp_path / "fixture" / task, task)
        for run, name in ((parent, "recognition"), (segmentation_run, "segmentation")):
            destination = tmp_path / name / "train" / task / "B1"
            destination.parent.mkdir(parents=True)
            run.rename(destination)
        baseline.mkdir()
        for name in ("report.json", "predictions.jsonl"):
            (baseline / name).touch()
        for phase in ("smoke", "train"):
            config = read_reference_config(benchmark_config(root, task, phase))
            assert config.task == task
            assert (config.page_limits.target is None) == (phase == "train")
    study = segmentation.Study(root, tmp_path, execution.output, execution.devices)
    assert segmentation.identity(study)["files"]
    for recipe in (Recipe.B1, Recipe.B2):
        planned = recognition.Study(
            execution,
            tmp_path,
            tmp_path / "segmentation",
            baselines,
            recipe,
            tmp_path / "recognition" if recipe == Recipe.B2 else None,
        )
        record = recognition.study_identity(planned)
        assert record["adaptation"]["gbachd"]["teacher"]["stage"] == (
            "abm" if recipe == Recipe.B2 else "direct"
        )


def test_example_gives_abm_a_source_unseen_character_in_both_budgets(tmp_path: Path) -> None:
    root = tmp_path / "mini"
    generate(root)
    prepare_custom_task("custom", root / "source.jsonl", root / "target.jsonl", tmp_path)
    task = tmp_path / "custom"
    data = read_training_data(task)
    tokens = frozenset(char.token for page in data.source_train for char in page.characters)
    assert tokens == {"口", "十"} and set(data.vocabulary.tokens) == tokens | {"田"}
    assert all(not page.characters for page in data.target_train + data.target_val)
    profile = read_profile(root / "profile.json", task.name)
    assert profile.decode.short_side == profile.decode.segmentation_teacher_short_side == 96
    smoke = read_reference_config(root / "smoke.json")
    formal = read_reference_config(root / "formal.json")
    require_matching_smoke(
        segmentation_identity(task, smoke, 1, decode=profile.decode, device_type="cpu"),
        segmentation_identity(task, formal, 1, decode=profile.decode, device_type="cpu"),
    )
    for config in (smoke, formal):
        pages = data.target_train[: config.page_limits.target]
        assert target_supervision(pages, tokens, 4).bridgeable_unseen == len(pages) > 0
        assert target_supervision(pages, tokens, 1).bridgeable_unseen == 0
