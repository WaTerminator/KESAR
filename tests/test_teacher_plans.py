"""Exercise the actual teacher, decoder, record and resume boundaries on a tiny page."""

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from kesar.data.adapters import build_page_record
from kesar.data.characters import character_set, recognition_coverage
from kesar.data.manifests import require_target_lines
from kesar.data.vocabulary import build_vocabulary
from kesar.geometry import box_polygon
from kesar.inference.config import INITIAL_DECODE
from kesar.models.recognition import Recognizer
from kesar.models.segmentation import Segmenter
from kesar.reasoning.matching import MatchingObjective
from kesar.runtime.distributed import DistributedContext, model_digest
from kesar.training.config import OSRScope, read_reference_config
from kesar.training.line_assignment import ABMLineAssignment
from kesar.training.recipes import MatchingTeacher, teacher_plan
from kesar.training.recognition import target_supervision
from kesar.training.refresh import prepare_refresh_inputs
from kesar.training.stages import stage_identity
from kesar.training.teacher import distributed_pseudo_snapshot, teacher_decode
from kesar.types import (
    Box,
    CharacterAnnotation,
    LineAnnotation,
    PageRecord,
    PseudoPage,
    PseudoStage,
)


def target_page(tmp_path: Path) -> PageRecord:
    # Red and green encode ink and affinity for a fixed two-channel convolution.
    image = np.full((128, 96, 3), 255, dtype=np.uint8)
    for y in (12, 48, 84):
        image[y : y + 28, 32:60] = 0
        image[y + 10 : y + 18, 42:50, 2] = 220
    image[24:98, 40:50, 1] = 0
    path = tmp_path / "page.png"
    Image.fromarray(image).save(path)
    line = LineAnnotation("line", box_polygon(Box(25, 6, 67, 119)), "乙甲乙", None)
    return build_page_record(path, "task", "train", True, (line,), (), ())


def teacher_models() -> tuple[Segmenter, Recognizer, nn.Linear]:
    with torch.no_grad():
        segmenter = nn.Conv2d(3, 2, kernel_size=2, stride=2)
        segmenter.weight.zero_()
        segmenter.weight[0, 0].fill_(-0.25)
        segmenter.weight[1, 1].fill_(-0.25)
        segmenter.bias.fill_(1)
        classifier = nn.Linear(1, 2)
        classifier.weight.zero_()
        classifier.bias.copy_(torch.tensor([1.0, 0.0]))
    recognizer = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), classifier)
    return cast(Segmenter, segmenter), cast(Recognizer, recognizer), classifier


@pytest.mark.parametrize("stage", ["raw", "ske", "ske_refresh", "osr", "direct", "abm"])
def test_teacher_snapshot_and_reload(tmp_path: Path, stage: PseudoStage) -> None:
    page = target_page(tmp_path)
    vocab = build_vocabulary((page,))
    config = read_reference_config(Path("configs/default.json"))
    decode = replace(INITIAL_DECODE, short_side=96, segmentation_teacher_short_side=96)
    context = DistributedContext(0, 1, torch.device("cpu"))
    segmenter, recognizer, _ = teacher_models()
    out = tmp_path / stage
    plan = teacher_plan(stage, config)

    def snapshot() -> tuple[PseudoPage, ...]:
        return distributed_pseudo_snapshot(
            (page,),
            plan,
            segmenter,
            recognizer if stage in ("direct", "abm", "osr") else None,
            vocab,
            context,
            1,
            out,
            2,
            decode,
        )

    pages = snapshot()
    assert snapshot() == pages
    if stage == "osr":
        plan = teacher_plan(stage, replace(config, osr_scope=OSRScope.COUNT_MISMATCH))
        with pytest.raises(ValueError, match="identity/content"):
            snapshot()
        plan = teacher_plan(stage, config)
    line = pages[0].lines[0]
    identity = json.loads((out / "artifact.json").read_text())["identity"]
    assert identity["schema"] == 3 and identity["stage"] == stage
    irrelevant = (
        replace(decode, short_side=64)
        if stage in ("raw", "ske", "ske_refresh", "osr")
        else replace(decode, segmentation_teacher_short_side=64)
    )
    assert identity["decode"] == teacher_decode(plan, irrelevant)
    assert identity["decode"] != teacher_decode(plan, INITIAL_DECODE)
    assert line.status == "accepted" and len(line.boxes) == 3
    if stage in ("raw", "ske", "ske_refresh", "osr"):
        assert "line_assignment" not in identity and "objective" not in identity
        assert (line.geometry is not None) == (stage != "raw")
        assert (identity["teacher_recognizer"] is not None) == (stage == "osr")
        if stage in ("ske_refresh", "osr"):
            assert identity["procedure"] == "submitted_rectified_quads_v2"
            assert identity["max_fragments"] == 4
            assert "osr_scope" not in identity
            assert "structure" not in identity
    else:
        direct = stage == "direct"
        assert identity["anchor_distance"] == (1 if direct else 4)
        assert identity["line_assignment"] == (
            "predicted_lines" if direct else "annotated_lines_v1"
        )
        assert line.direct_matches == 2 and line.propagated_matches == int(not direct)
        assert recognition_coverage(
            pages, frozenset("乙")
        ).propagated_source_unseen_characters == int(not direct)
    (out / "records.jsonl").write_text("")
    with pytest.raises(ValueError, match="identity/content"):
        snapshot()


@pytest.mark.parametrize(
    ("scope", "expected_workers"),
    [(OSRScope.ALL_LINES, 2), (OSRScope.COUNT_MISMATCH, 3), (OSRScope.LCS_LOCAL, 3)],
)
def test_osr_prefetch_preserves_mixed_page_order_and_scores(
    tmp_path: Path, scope: OSRScope, expected_workers: int
) -> None:
    page = target_page(tmp_path)
    # Cross the six-page prefetch window with alternating equal and unequal counts.
    pages = tuple(
        replace(
            page,
            page_id=f"page-{i}",
            lines=(replace(page.lines[0], text="乙甲" if i % 2 else "乙甲乙"),),
        )
        for i in range(7)
    )
    config = replace(read_reference_config(Path("configs/default.json")), osr_scope=scope)
    segmenter, recognizer, _ = teacher_models()
    args = (
        pages,
        teacher_plan("osr", config),
        segmenter,
        recognizer,
        build_vocabulary(pages),
        DistributedContext(0, 1, torch.device("cpu")),
        1,
    )
    decode = replace(INITIAL_DECODE, segmentation_teacher_short_side=96)
    serial = distributed_pseudo_snapshot(*args, tmp_path / "serial", 1, decode)
    output = tmp_path / "concurrent"
    parallel = distributed_pseudo_snapshot(*args, output, 3, decode)
    assert parallel == serial
    assert (
        json.loads((output / "artifact.json").read_text())["cpu_workers_per_rank"]
        == expected_workers
    )
    if scope == OSRScope.LCS_LOCAL:
        assert all(page.lines[0].detail.startswith("OSR local ") for page in parallel)
    else:
        assert parallel[1].lines[0].detail.startswith("OSR score=")
        assert parallel[0].lines[0].detail.startswith("OSR kept") == (
            scope == OSRScope.COUNT_MISMATCH
        )


@pytest.mark.parametrize("assignment", list(ABMLineAssignment))
def test_t6_reuses_pixels_but_realigns_after_recognizer_update(
    tmp_path: Path, assignment: ABMLineAssignment
) -> None:
    pages = (target_page(tmp_path),)
    vocab = build_vocabulary(pages)
    teacher = MatchingTeacher("abm", MatchingObjective.ANCHORS, assignment)
    decode = replace(INITIAL_DECODE, short_side=96, recognition_batch=2)
    context = DistributedContext(0, 1, torch.device("cpu"))
    segmenter, recognizer, classifier = teacher_models()
    segmenter.eval().requires_grad_(False)
    digest = model_digest(segmenter, context)
    inputs = prepare_refresh_inputs(tmp_path, pages, teacher, segmenter, digest, decode, context)
    counts = []
    for epoch in (1, 2):
        if epoch == 2:
            with torch.no_grad():
                classifier.bias.copy_(torch.tensor([0.0, 1.0]))
        args = (pages, teacher, segmenter, recognizer, vocab, context, epoch)
        expected = distributed_pseudo_snapshot(*args, tmp_path / f"raw-{epoch}", 1, decode)
        actual = distributed_pseudo_snapshot(
            *args, tmp_path / f"fast-{epoch}", 1, decode, refresh=inputs
        )
        assert actual == expected
        assert (
            distributed_pseudo_snapshot(
                *args, tmp_path / f"fast-{epoch}", 1, decode, refresh=inputs
            )
            == actual
        )
        counts.append(len(actual[0].characters))
        raw = character_set(pages, expected, vocab, tmp_path / f"original-{epoch}", 96)
        fast = character_set(
            pages,
            actual,
            vocab,
            tmp_path / f"selected-{epoch}",
            96,
            selected_pixels=inputs.accepted_pixels,
        )
        assert raw.record == fast.record
    # The second prediction anchors the middle token and propagates from START.
    assert counts == [3, 2]
    line = actual[0].lines[0]
    with pytest.raises(ValueError, match="candidate order"):
        inputs.check_restored((replace(actual[0], lines=(replace(line, boxes=line.boxes[::-1]),)),))
    with pytest.raises(ValueError, match="frozen teacher"):
        distributed_pseudo_snapshot(
            *args, tmp_path / "wrong", 1, replace(decode, short_side=64), refresh=inputs
        )


def test_stage_identity_is_sensitive_only_to_active_teacher_and_loss(tmp_path: Path) -> None:
    base = read_reference_config(Path("configs/mth.json"))
    variant = replace(
        base,
        abm_line_assignment=ABMLineAssignment.ANNOTATED,
        abm_objective=MatchingObjective.ANCHORS,
    )
    vocab = build_vocabulary((target_page(tmp_path),))

    for stage in ("raw", "ske", "direct", "abm", "ske_refresh", "osr"):
        training = base.abductive_recognition if stage in ("direct", "abm") else base.structure
        identities = [
            stage_identity("test", training, config, vocab, "pages", "code", (), stage)
            for config in (
                base,
                variant,
                replace(base, recognition_logit_adjustment=0.18),
                replace(base, osr_scope=OSRScope.COUNT_MISMATCH),
            )
        ]
        assert (identities[0] != identities[1]) == (stage == "abm")
        assert (identities[0] != identities[2]) == (stage in ("direct", "abm"))
        assert (identities[0] != identities[3]) == (stage == "osr")
    with pytest.raises(ValueError, match="ABM recognition stage"):
        MatchingTeacher("direct", MatchingObjective.COVERAGE, ABMLineAssignment.ANNOTATED)
    with pytest.raises(ValueError, match="K=1"):
        MatchingTeacher("direct", MatchingObjective.ANCHORS, ABMLineAssignment.PREDICTED)


def test_active_slice_and_possible_abm_intervals(tmp_path: Path) -> None:
    page = target_page(tmp_path)

    def example(text: str) -> PageRecord:
        return replace(page, lines=(replace(page.lines[0], text=text),))

    source = frozenset("乙")
    pages = (example("乙乙"), example("甲乙"), example("乙甲"), example("甲甲甲甲乙"))
    full = target_supervision(pages, source, 4)
    assert full.source_unseen == 6 and full.bridgeable_unseen == 1
    assert target_supervision(pages[:1], source, 4).source_unseen == 0
    assert target_supervision(pages, frozenset("甲乙"), 4).source_unseen == 0
    assert target_supervision(pages, source, 1).bridgeable_unseen == 0
    assert target_supervision((page,), source, 4).bridgeable_unseen == 1

    blank = replace(page, lines=())
    require_target_lines((page, blank), "train")
    with pytest.raises(ValueError, match="no usable"):
        require_target_lines((blank,), "train")
    with pytest.raises(ValueError, match="without character truth"):
        require_target_lines(
            (replace(page, characters=(CharacterAnnotation(Box(0, 0, 5, 5), "甲"),)),), "train"
        )
