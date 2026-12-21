"""Validate training inputs before opening a new run or resuming an existing one."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import torch

from kesar.artifacts.provenance import repository_revision
from kesar.artifacts.serialization import file_hash, write_json
from kesar.artifacts.weights import read_object
from kesar.data.manifests import require_target_lines
from kesar.data.tasks import PreparedTask, read_training_data
from kesar.runtime.distributed import DistributedContext, shard_indices, synchronize
from kesar.training.config import PageLimits
from kesar.types import PageRecord


def load_training_inputs(task: Path, output: Path, identity: dict[str, object]) -> PreparedTask:
    """Reject incompatible resumes before scanning the corpus on every rank."""
    if output.exists():
        if read_object(output / "run.json").get("identity") != identity:
            raise ValueError(f"Training source, configuration, execution or data changed: {output}")
        if file_hash(output / "vocabulary.json") != file_hash(task / "vocabulary.json"):
            raise ValueError(f"Run vocabulary changed: {output}")
    return read_training_data(task)


def initialize_run(task: Path, output: Path, identity: dict[str, object]) -> None:
    """The primary rank publishes the run after all ranks have checked the inputs."""
    if output.exists():
        return
    revision = repository_revision()
    output.mkdir(parents=True)
    (output / "vocabulary.json").write_bytes((task / "vocabulary.json").read_bytes())
    write_json(
        output / "run.json",
        {
            "identity": identity,
            "git_revision": revision,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "torch": str(torch.__version__),
        },
    )


def verify_images(pages: tuple[PageRecord, ...], context: DistributedContext) -> None:
    """Hash each active image once across all ranks before creating model or run state."""
    for index in shard_indices(len(pages), context):
        page = pages[index]
        if file_hash(Path(page.image_path)) != page.image_sha256:
            raise ValueError(f"Image changed after preparation: {page.image_path}")
    synchronize(context)


def training_pages(
    data: PreparedTask,
    limits: PageLimits,
    context: DistributedContext,
    workflow: Literal["segmentation", "source_recognition", "recognition", "reference"],
) -> PreparedTask:
    """Validate the exact subset used by this run, including limited smoke tests."""
    source = data.source_train[: limits.source]
    validation = data.source_val[: limits.validation]
    if not source or not validation:
        raise ValueError("Training requires nonempty source train and validation sets")
    if workflow in ("segmentation", "reference") and not any(
        line.ignore_reason is None and line.text for page in validation for line in page.lines
    ):
        raise ValueError("T1 detection validation requires usable source_val lines")
    if workflow == "source_recognition":
        verify_images(source + validation, context)
        return PreparedTask(source, validation, (), (), data.vocabulary)
    target = data.target_train[: limits.target]
    target_val = data.target_val[: limits.validation]
    require_target_lines(target, "train")
    require_target_lines(target_val, "val")
    verify_images(source + validation + target + target_val, context)
    return PreparedTask(source, validation, target, target_val, data.vocabulary)
