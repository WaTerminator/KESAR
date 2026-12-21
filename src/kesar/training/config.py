"""Typed stage budgets, precision and data-loader configuration."""

import json
from dataclasses import dataclass
from enum import StrEnum
from math import cos, isfinite, pi
from pathlib import Path

from kesar.artifacts.serialization import number, object_mapping, text_value
from kesar.inference.structure_regions import StructureProcedure
from kesar.models.initialization import Initialization
from kesar.reasoning.matching import MatchingObjective
from kesar.reasoning.recombination import OSRScope as OSRScope
from kesar.runtime.averaging import ParameterAveraging
from kesar.runtime.distributed import Precision
from kesar.training.line_assignment import ABMLineAssignment
from kesar.training.losses import TARGET_ADAPTATION_OHEM, SegmentationObjective
from kesar.training.recognition_logit_adjustment import validate_recognition_logit_adjustment


class Schedule(StrEnum):
    SEGMENTATION = "segmentation_cosine"
    SUBMITTED_SKE = "submitted_ske_warmup3_cosine60"
    RECOGNITION = "recognition_warmup_cosine"


@dataclass(frozen=True)
class StageConfig:
    epochs: int
    global_batch: int
    source_batch: int
    learning_rate: float
    weight_decay: float
    schedule: Schedule
    segmentation_objective: SegmentationObjective = SegmentationObjective.VALID_PIXELS
    parameter_averaging: ParameterAveraging = ParameterAveraging.NONE
    target_region_minimum_negatives: int = TARGET_ADAPTATION_OHEM[0].minimum_negatives

    def __post_init__(self) -> None:
        if (
            type(self.target_region_minimum_negatives) is not int
            or self.target_region_minimum_negatives < 0
        ):
            raise ValueError("Target region minimum negatives must be a nonnegative integer")
        if (
            self.target_region_minimum_negatives != TARGET_ADAPTATION_OHEM[0].minimum_negatives
            and self.segmentation_objective != SegmentationObjective.SUBMITTED
        ):
            raise ValueError("Target region minimum negatives require submitted v3 mining")
        if not isinstance(self.segmentation_objective, SegmentationObjective) or not isinstance(
            self.parameter_averaging, ParameterAveraging
        ):
            raise ValueError("Unknown stage loss or parameter-averaging policy")
        if (
            self.schedule == Schedule.RECOGNITION
            and self.segmentation_objective != SegmentationObjective.VALID_PIXELS
        ):
            raise ValueError("SKE segmentation objectives do not apply to recognition")
        if self.source_batch == self.global_batch and (
            self.segmentation_objective == SegmentationObjective.SUBMITTED
        ):
            raise ValueError("Submitted v3 mining requires a mixed adaptation stage")
        if (
            min(self.epochs, self.global_batch) < 1
            or not 0 <= self.source_batch <= self.global_batch
        ):
            raise ValueError("Stages require positive epochs/batch and a valid source mixture")
        if (
            not isfinite(self.learning_rate)
            or self.learning_rate <= 0
            or not isfinite(self.weight_decay)
            or self.weight_decay < 0
        ):
            raise ValueError("Learning rate and weight decay must be finite and valid")


@dataclass(frozen=True)
class StageBudget:
    """Execution ceiling and validation cadence, independent of schedule length."""

    stop_after_epoch: int
    validate_every: int

    def __post_init__(self) -> None:
        if (
            type(self.stop_after_epoch) is not int
            or type(self.validate_every) is not int
            or min(self.stop_after_epoch, self.validate_every) < 1
        ):
            raise ValueError("Stage execution and validation intervals must be positive")


@dataclass(frozen=True)
class PageLimits:
    source: int | None
    target: int | None
    validation: int | None


@dataclass(frozen=True)
class ReferenceConfig:
    task: str
    seed: int
    page_limits: PageLimits
    patch_size: int
    precision: Precision
    workers: int
    pseudo_workers: int
    initialization: Initialization
    segmentation: StageConfig
    recognition: StageConfig
    structure: StageConfig
    abductive_recognition: StageConfig
    joint_segmentation: StageConfig
    refreshed_recognition: StageConfig
    abm_objective: MatchingObjective = MatchingObjective.ANCHORS
    abm_line_assignment: ABMLineAssignment = ABMLineAssignment.ANNOTATED
    recognition_logit_adjustment: float = 0.0
    ske_procedure: StructureProcedure = StructureProcedure.RECTIFIED_QUADS
    osr_scope: OSRScope = OSRScope.ALL_LINES
    joint_rounds: int = 1

    def __post_init__(self) -> None:
        if not self.task or not self.task.strip() or Path(self.task).name != self.task:
            raise ValueError("Task must be a nonempty dataset directory name")
        if type(self.joint_rounds) is not int or self.joint_rounds < 1:
            raise ValueError("joint_rounds must be a positive integer")
        if not isinstance(self.osr_scope, OSRScope):
            raise ValueError("Unknown OSR scope")
        if self.ske_procedure not in (
            StructureProcedure.RESPONSE_SUPPORTED,
            StructureProcedure.RECTIFIED_QUADS,
        ):
            raise ValueError("Unsupported SKE structure procedure")
        if (
            self.seed < 0
            or self.workers < 0
            or self.pseudo_workers < 1
            or self.patch_size < 32
            or self.patch_size % 32
        ):
            raise ValueError("Invalid seed, worker count or segmentation patch size")
        if any(
            value is not None and value < 1
            for value in (
                self.page_limits.source,
                self.page_limits.target,
                self.page_limits.validation,
            )
        ):
            raise ValueError("Page limits must be positive or null")
        if self.segmentation.source_batch != self.segmentation.global_batch:
            raise ValueError("Pretraining segmentation must use only source pages")
        for stage in (self.structure, self.joint_segmentation):
            if not 0 < stage.source_batch < stage.global_batch:
                raise ValueError("Weak segmentation must include source and target pages")
        for stage in (self.segmentation, self.joint_segmentation):
            if stage.schedule != Schedule.SEGMENTATION:
                raise ValueError("Segmentation stages require the segmentation cosine schedule")
        if self.structure.schedule not in (Schedule.SEGMENTATION, Schedule.SUBMITTED_SKE):
            raise ValueError("SKE requires a segmentation schedule")
        if self.structure.schedule == Schedule.SUBMITTED_SKE and (
            self.ske_procedure != StructureProcedure.RECTIFIED_QUADS
            or self.structure.segmentation_objective != SegmentationObjective.SUBMITTED
            or self.structure.parameter_averaging != ParameterAveraging.SUBMITTED
        ):
            raise ValueError(
                "The submitted SKE recipe requires quadrilateral geometry, v3 loss and EMA"
            )
        validate_recognition_logit_adjustment(self.recognition_logit_adjustment)
        if self.recognition.parameter_averaging != ParameterAveraging.NONE:
            raise ValueError("Source recognition pretraining retains unaveraged checkpoints")
        for stage in (self.recognition, self.abductive_recognition, self.refreshed_recognition):
            if stage.schedule != Schedule.RECOGNITION or stage.source_batch != 0:
                raise ValueError(
                    "Recognition stages use a concatenated pool and the recognition schedule"
                )

    @property
    def stages(self) -> dict[str, StageConfig]:
        return {
            "segmentation": self.segmentation,
            "recognition": self.recognition,
            "structure": self.structure,
            "abductive_recognition": self.abductive_recognition,
            "joint_segmentation": self.joint_segmentation,
            "refreshed_recognition": self.refreshed_recognition,
        }

    def validate_device(self, device_type: str) -> None:
        if device_type not in ("cpu", "cuda"):
            raise ValueError(f"Training supports CPU and CUDA devices: {device_type}")
        if device_type == "cpu" and self.precision != Precision.FP32:
            raise ValueError("CPU training requires an explicit fp32 configuration")

    def validate_world_size(self, world_size: int, *active: str) -> None:
        if world_size < 1:
            raise ValueError("World size must be positive")
        stages = self.stages
        for name in active or tuple(stages):
            stage = stages[name]
            if stage.global_batch % world_size or stage.global_batch < max(2, world_size):
                raise ValueError(
                    f"Global batch {stage.global_batch} cannot be split over {world_size} ranks"
                )
            if stage.source_batch and stage.source_batch % world_size:
                raise ValueError(
                    f"Source mixture {stage.source_batch} cannot be split equally over {world_size} ranks"
                )


def _integer(value: object, name: str) -> int:
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer")
    return value


def read_stage_config(value: object, context: str) -> StageConfig:
    """Parse current or historical stage fields using the declared optional defaults."""
    raw = object_mapping(value, context)
    required = {
        "epochs",
        "global_batch",
        "source_batch",
        "learning_rate",
        "weight_decay",
        "schedule",
    }
    if not required <= raw.keys() or raw.keys() - required - {
        "segmentation_objective",
        "parameter_averaging",
        "target_region_minimum_negatives",
    }:
        raise ValueError(f"Unexpected stage configuration fields: {context}")
    return StageConfig(
        _integer(raw["epochs"], "epochs"),
        _integer(raw["global_batch"], "global_batch"),
        _integer(raw["source_batch"], "source_batch"),
        number(raw["learning_rate"], "learning_rate"),
        number(raw["weight_decay"], "weight_decay"),
        Schedule(text_value(raw["schedule"], "schedule")),
        SegmentationObjective(
            text_value(
                raw.get("segmentation_objective", SegmentationObjective.VALID_PIXELS.value),
                "segmentation objective",
            )
        ),
        ParameterAveraging(
            text_value(
                raw.get("parameter_averaging", ParameterAveraging.NONE.value),
                "parameter averaging",
            )
        ),
        _integer(
            raw.get(
                "target_region_minimum_negatives",
                TARGET_ADAPTATION_OHEM[0].minimum_negatives,
            ),
            "target region minimum negatives",
        ),
    )


def read_reference_config(path: Path) -> ReferenceConfig:
    return parse_reference_config(object_mapping(json.loads(path.read_text()), str(path)))


def parse_reference_config(data: dict[str, object]) -> ReferenceConfig:
    stage_names = (
        "segmentation",
        "recognition",
        "structure",
        "abductive_recognition",
        "joint_segmentation",
        "refreshed_recognition",
    )
    expected = {
        "task",
        "seed",
        "page_limits",
        "patch_size",
        "precision",
        "workers",
        "pseudo_workers",
        "initialization",
        *stage_names,
    }
    optional = {
        "abm_objective",
        "abm_line_assignment",
        "recognition_logit_adjustment",
        "ske_procedure",
        "osr_scope",
        "joint_rounds",
    }
    if not expected <= data.keys() or data.keys() - expected - optional:
        raise ValueError(
            f"Reference configuration fields differ: missing={expected - data.keys()}, extra={data.keys() - expected - optional}"
        )
    limits = object_mapping(data["page_limits"], "page limits")
    if limits.keys() != {"source", "target", "validation"}:
        raise ValueError("Page limits require exactly source, target and validation")
    page_limits = PageLimits(
        *(
            None if limits[name] is None else _integer(limits[name], name)
            for name in ("source", "target", "validation")
        )
    )
    stages = [read_stage_config(data[name], name) for name in stage_names]
    return ReferenceConfig(
        text_value(data["task"], "task"),
        _integer(data["seed"], "seed"),
        page_limits,
        _integer(data["patch_size"], "patch_size"),
        Precision(text_value(data["precision"], "precision")),
        _integer(data["workers"], "workers"),
        _integer(data["pseudo_workers"], "pseudo_workers"),
        Initialization(text_value(data["initialization"], "initialization")),
        stages[0],
        stages[1],
        stages[2],
        stages[3],
        stages[4],
        stages[5],
        abm_objective=MatchingObjective(
            text_value(data.get("abm_objective", MatchingObjective.ANCHORS.value), "ABM objective")
        ),
        abm_line_assignment=ABMLineAssignment(
            text_value(
                data.get("abm_line_assignment", ABMLineAssignment.ANNOTATED.value),
                "ABM line assignment",
            )
        ),
        recognition_logit_adjustment=number(
            data.get("recognition_logit_adjustment", 0.0),
            "Recognition logit adjustment",
        ),
        ske_procedure=StructureProcedure(
            text_value(
                data.get("ske_procedure", StructureProcedure.RECTIFIED_QUADS.value),
                "SKE procedure",
            )
        ),
        joint_rounds=_integer(data.get("joint_rounds", 1), "joint_rounds"),
        osr_scope=OSRScope(
            text_value(data.get("osr_scope", OSRScope.ALL_LINES.value), "OSR scope")
        ),
    )


def epoch_learning_rate(config: StageConfig, epoch: int) -> float:
    """Reconstruct the epoch schedule directly from checkpoint progress."""
    if not 0 <= epoch < config.epochs:
        raise ValueError(f"Epoch {epoch} lies outside a {config.epochs}-epoch stage")
    if config.schedule == Schedule.SUBMITTED_SKE:
        if epoch < 3:
            return config.learning_rate * (0.3 + 0.7 * epoch / 3)
        return 3e-6 + (config.learning_rate - 3e-6) * (1 + cos(pi * (epoch - 3) / 60)) / 2
    if config.schedule == Schedule.SEGMENTATION:
        return config.learning_rate * (0.1 + 0.9 * (1 + cos(pi * epoch / config.epochs)) / 2)
    # Short smoke stages retain some cosine training after their warmup.
    warmup = min(3, max(0, config.epochs - 1))
    if epoch < warmup:
        return config.learning_rate * (0.1 + 0.9 * epoch / warmup)
    fraction = (epoch - warmup) / (config.epochs - warmup)
    return 1e-6 + (config.learning_rate - 1e-6) * (1 + cos(pi * fraction)) / 2
