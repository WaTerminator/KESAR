"""Round and model-pair names shared by joint training, replay and analysis."""

from dataclasses import dataclass
from pathlib import Path

from kesar.artifacts.serialization import object_mapping, positive_integer

JOINT_STAGES = ("T5_osr", "T6_recognition")


@dataclass(frozen=True)
class JointRound:
    index: int
    total: int

    @property
    def directory(self) -> Path:
        # A single pass retains the original on-disk layout.
        return Path() if self.total == 1 else Path("rounds") / f"{self.index:04d}"

    @property
    def segmentation(self) -> str:
        return "t5_t4" if self.total == 1 else f"round_{self.index:04d}_t5"

    @property
    def recognition(self) -> str:
        return "t5_t6" if self.total == 1 else f"round_{self.index:04d}_t6"


def joint_rounds(count: int) -> tuple[JointRound, ...]:
    positive_integer(count, "joint_rounds")
    return tuple(JointRound(i, count) for i in range(1, count + 1))


def recorded_rounds(identity: dict[str, object]) -> tuple[JointRound, ...]:
    config = object_mapping(identity["config"], "joint config")
    return joint_rounds(positive_integer(config.get("joint_rounds", 1), "joint_rounds"))


def joint_stage_paths(rounds: tuple[JointRound, ...]) -> tuple[str, ...]:
    return tuple(str(r.directory / stage) for r in rounds for stage in JOINT_STAGES)


def prediction_path(root: Path, pair: str, final: JointRound) -> Path:
    if pair == final.recognition:
        return root / "validation_predictions.jsonl"
    return root / f"{pair}_predictions.jsonl"
