"""Read the delivered B2 pair and verify the actual T3 and T4 training settings."""

from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from kesar.artifacts.checkpoints import (
    LAST_EPOCH,
    STAGE_SCHEMA,
    CheckpointIdentity,
    read_checkpoint_identity,
)
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, object_mapping, text_value
from kesar.artifacts.weights import (
    JOINT_SCHEMA,
    FrozenStage,
    copy_checkpoint,
    copy_stage_weights,
    inspect_completed_recognition_stage,
    read_object,
)
from kesar.data.tasks import training_data_identity
from kesar.inference.bundles import ModelBundle, load_recognition_bundle
from kesar.inference.config import decode_record
from kesar.inference.structure_regions import StructureProcedure
from kesar.runtime.distributed import DistributedContext
from kesar.training.config import ReferenceConfig, read_stage_config
from kesar.training.line_assignment import ABMLineAssignment
from kesar.training.recipes import Recipe, active_stages, adaptation_settings, recipe_plan


@dataclass(frozen=True)
class JointParent:
    directory: Path
    t3_identity: CheckpointIdentity
    t4: FrozenStage
    bundle: ModelBundle
    run_sha256: str
    delivery_sha256: str
    t3_run_sha256: str

    def copy_to(self, destination: Path) -> None:
        copy_checkpoint(
            self.directory / "pretrained/T3_structure.pt",
            self.bundle.origin.segmenter.checkpoint_sha256,
            destination / "T3_structure.pt",
        )
        copy_stage_weights(self.t4, destination)


def _training_settings(parent: dict[str, object], config: ReferenceConfig) -> str:
    """T4 templates can contain unused T3 defaults. Follow the original T3 manifest."""
    source = object_mapping(parent["segmentation_source"], "B2 segmentation source")
    manifest = Path(text_value(source["directory"], "T3 directory")) / "run.json"
    digest = file_hash(manifest)
    if digest != source["run_sha256"]:
        raise ValueError(f"Original T3 training manifest changed: {manifest}")
    identity = object_mapping(read_object(manifest)["identity"], "T3 run identity")
    if identity["source_sha256"] != source["training_source_sha256"]:
        raise ValueError(f"T3 source differs from the B2 record: {manifest}")
    if identity.get("schema") == "staged-ske-comparison-v1":
        if identity.get("plan_sha256") != source.get("plan_sha256"):
            raise ValueError(f"Staged SKE plan differs from the B2 record: {manifest}")
    elif (
        identity.get("recipe") != "B1"
        or identity.get("task") != source["task"]
        or identity.get("data_files") != source["data_files"]
    ):
        raise ValueError(f"Expected the original SKE run for this task: {manifest}")
    structure = object_mapping(identity["config"], "T3 training configuration")
    recognition = object_mapping(parent["config"], "T4 training configuration")
    for run, stage, expected in (
        (identity, "structure", adaptation_settings("ske", config)),
        (parent, "abductive_recognition", adaptation_settings("abm", config)),
    ):
        if run.get("stage_schema") == STAGE_SCHEMA:
            active = object_mapping(run.get("active_stages"), "parent active stages")
            if active.get(stage) != expected:
                raise ValueError(f"Joint teacher differs from the recorded {stage} settings")
    for name, settings in (("T3", structure), ("T4", recognition)):
        if settings["task"] != config.task or object_mapping(settings["page_limits"], name) != {
            "source": None,
            "target": None,
            "validation": None,
        }:
            raise ValueError(f"Joint optimization requires full-data {name} for {config.task}")
    t3 = read_stage_config(structure["structure"], "parent T3")
    t4 = read_stage_config(recognition["abductive_recognition"], "parent T4")
    t5 = config.joint_segmentation
    # Pre-policy runs used response-supported SKE and predicted ABM lines.
    procedure = structure.get("ske_procedure", StructureProcedure.RESPONSE_SUPPORTED.value)
    if (
        structure.get("patch_size") != config.patch_size
        or procedure != config.ske_procedure.value
        or structure.get("ske_supervision", "reference") != "reference"
        or structure.get("ske_training_view", "reference") != "reference"
        or structure.get("ske_teacher", "current") != "current"
        or structure.get("ske_target_region_negative_weight", 1.0) != 1.0
        or t3.segmentation_objective != t5.segmentation_objective
        or t3.target_region_minimum_negatives != t5.target_region_minimum_negatives
        or t3.parameter_averaging != t5.parameter_averaging
    ):
        raise ValueError(
            "T5 must retain the original T3 geometry, procedure, objective, mining and EMA"
        )
    if (
        recognition.get("abm_line_assignment", ABMLineAssignment.PREDICTED.value)
        != config.abm_line_assignment.value
        or recognition.get("abm_objective") != config.abm_objective.value
        or recognition.get("recognition_weighting", "uniform_characters_v1")
        != "uniform_characters_v1"
        or recognition.get("target_character_augmentation", "pseudo") != "pseudo"
        or recognition.get("recognition_logit_adjustment", 0.0)
        != config.recognition_logit_adjustment
        or t4.parameter_averaging != config.refreshed_recognition.parameter_averaging
    ):
        raise ValueError(
            "T6 must retain the delivered T4 grouping, matching objective, calibration and EMA"
        )
    return digest


def inspect_joint_parent(run: Path, task: Path, config: ReferenceConfig) -> JointParent:
    run = run.resolve()
    task = task.resolve()
    identity = object_mapping(read_object(run / "run.json")["identity"], "joint parent")
    if identity.get("recipe") != "B2" or config.task != task.name:
        raise ValueError(f"Joint optimization requires a delivered B2 for {config.task}: {run}")
    t4 = inspect_completed_recognition_stage(run, task)
    digest = _training_settings(identity, config)
    bundle = load_recognition_bundle(
        run, torch.device("cpu"), report=read_object(run / "verification.json"), selected=t4
    )
    source = object_mapping(identity["segmentation_source"], "T3 source")
    t3 = object_mapping(source["t3"], "frozen T3")
    return JointParent(
        run,
        read_checkpoint_identity(t3["identity"], "frozen T3"),
        t4,
        bundle,
        file_hash(run / "run.json"),
        file_hash(run / "delivery/verification.json"),
        digest,
    )


def joint_identity(
    task: Path,
    config: ReferenceConfig,
    parent: JointParent,
    recipe: Recipe,
    context: DistributedContext,
) -> dict[str, object]:
    if recipe not in (Recipe.B2, Recipe.B3):
        raise ValueError("Joint optimization compares B2 refresh and B3 OSR")
    config.validate_device(context.device.type)
    origin = parent.bundle.origin
    plan = recipe_plan(recipe)
    return {
        "schema": JOINT_SCHEMA,
        "stage_schema": STAGE_SCHEMA,
        "checkpoint_policy": LAST_EPOCH,
        "task": str(task.resolve()),
        "recipe": recipe.value,
        "config": asdict(config),
        "active_stages": active_stages(
            config,
            context.world_size,
            {
                "joint_segmentation": plan.joint_stage,
                "refreshed_recognition": plan.recognition_stage,
            },
        ),
        "parent": {
            "directory": str(parent.directory),
            "run_sha256": parent.run_sha256,
            "delivery_sha256": parent.delivery_sha256,
            "t3_run_sha256": parent.t3_run_sha256,
            "segmenter": asdict(parent.t3_identity),
            "recognizer": asdict(parent.t4.identity),
            "origin": asdict(origin),
        },
        "decode": decode_record(origin.recorded_decode),
        "sampling": "paired-refresh-v1",
        "source_sha256": source_digest(),
        "world_size": context.world_size,
        "device_type": context.device.type,
        **training_data_identity(task),
    }
