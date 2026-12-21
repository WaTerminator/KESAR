"""Define the B0-B3 mechanism controls and their enabled stages."""

from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Literal

from kesar.inference.structure_regions import StructureProcedure, validate_structure_procedure
from kesar.reasoning.matching import MatchingObjective
from kesar.training.config import OSRScope, ReferenceConfig
from kesar.training.line_assignment import ABMLineAssignment, validate_line_assignment
from kesar.types import PseudoStage, StructureStage


class Recipe(StrEnum):
    B0 = "B0"
    B1 = "B1"
    B2 = "B2"
    B3 = "B3"


@dataclass(frozen=True)
class RecipePlan:
    recipe: Recipe
    structure_stage: StructureStage
    recognition_stage: Literal["direct", "abm"]
    joint_stage: Literal["raw", "ske_refresh", "osr"]


def recipe_plan(recipe: Recipe) -> RecipePlan:
    """B2 refreshes SKE at T5 and trains for the same steps as B3's OSR."""
    return {
        Recipe.B0: RecipePlan(recipe, "raw", "direct", "raw"),
        Recipe.B1: RecipePlan(recipe, "ske", "direct", "ske_refresh"),
        Recipe.B2: RecipePlan(recipe, "ske", "abm", "ske_refresh"),
        Recipe.B3: RecipePlan(recipe, "ske", "abm", "osr"),
    }[recipe]


@dataclass(frozen=True)
class StructureTeacher:
    stage: StructureStage
    procedure: StructureProcedure

    def __post_init__(self) -> None:
        validate_structure_procedure(self.stage, self.procedure)


@dataclass(frozen=True)
class MatchingTeacher:
    stage: Literal["direct", "abm"]
    objective: MatchingObjective
    line_assignment: ABMLineAssignment
    anchor_distance: int = field(init=False)

    def __post_init__(self) -> None:
        validate_line_assignment(self.stage, self.line_assignment)
        if self.stage == "direct" and self.objective != MatchingObjective.COVERAGE:
            raise ValueError("Direct matching uses the K=1 maximum-coverage objective")
        object.__setattr__(self, "anchor_distance", 1 if self.stage == "direct" else 4)


@dataclass(frozen=True)
class JointTeacher:
    """T5 uses the same SKE proposals and partition eligibility in both arms."""

    stage: Literal["ske_refresh", "osr"]
    procedure: StructureProcedure
    osr_scope: OSRScope = OSRScope.ALL_LINES
    max_fragments: int = field(init=False, default=4)

    def __post_init__(self) -> None:
        validate_structure_procedure("ske", self.procedure)
        if not isinstance(self.osr_scope, OSRScope):
            raise ValueError("Unknown OSR scope")
        if self.stage != "osr" and self.osr_scope != OSRScope.ALL_LINES:
            raise ValueError("Only the OSR teacher can restrict recombination")


Teacher = StructureTeacher | MatchingTeacher | JointTeacher


def teacher_plan(stage: PseudoStage, config: ReferenceConfig) -> Teacher:
    """Project the shared template onto the parameters this teacher actually consumes."""
    if stage == "raw":
        return StructureTeacher(stage, StructureProcedure.RESPONSE_SUPPORTED)
    if stage == "ske":
        return StructureTeacher(stage, config.ske_procedure)
    if stage == "direct":
        return MatchingTeacher(stage, MatchingObjective.COVERAGE, ABMLineAssignment.PREDICTED)
    if stage == "abm":
        return MatchingTeacher(stage, config.abm_objective, config.abm_line_assignment)
    if stage == "ske_refresh":
        return JointTeacher(stage, config.ske_procedure)
    if stage == "osr":
        return JointTeacher(stage, config.ske_procedure, config.osr_scope)
    raise ValueError(f"Unknown teacher stage: {stage}")


def teacher_record(teacher: Teacher) -> dict[str, object]:
    """Keep the historical teacher identity for SKE refresh and unrestricted OSR."""
    record = asdict(teacher)
    if isinstance(teacher, JointTeacher) and teacher.osr_scope == OSRScope.ALL_LINES:
        del record["osr_scope"]
    return record


def adaptation_settings(stage: PseudoStage, config: ReferenceConfig) -> dict[str, object]:
    """Record teacher decisions separately from training-only loss settings."""
    teacher = teacher_plan(stage, config)
    settings: dict[str, object] = {"teacher": teacher_record(teacher)}
    if isinstance(teacher, MatchingTeacher):
        settings["recognition_logit_adjustment"] = config.recognition_logit_adjustment
    return settings


def active_stages(
    config: ReferenceConfig, world_size: int, stages: dict[str, PseudoStage | None]
) -> dict[str, dict[str, object]]:
    """Validate only trained stages. A source-only stage has no teacher."""
    config.validate_world_size(world_size, *stages)
    result: dict[str, dict[str, object]] = {}
    for name, mechanism in stages.items():
        if mechanism is None and config.stages[name].epochs < 2:
            raise ValueError(f"{name} needs at least two epochs to verify a loss decrease")
        result[name] = {} if mechanism is None else adaptation_settings(mechanism, config)
    return result
