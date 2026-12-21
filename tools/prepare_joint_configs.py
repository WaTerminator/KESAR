"""Generate fixed-round joint configurations from the benchmark templates."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

from kesar.artifacts.provenance import repository_root
from kesar.artifacts.serialization import write_json
from kesar.artifacts.weights import read_object
from kesar.reasoning.matching import MatchingObjective
from kesar.runtime.distributed import Precision
from kesar.training.config import OSRScope, parse_reference_config, read_reference_config


def mth_control(template: Path) -> dict[str, object]:
    """Match the delivered T4 and the T5 learning rate used for the MTH comparison."""
    base = read_reference_config(template)
    config = replace(
        base,
        abm_objective=MatchingObjective.ANCHORS,
        joint_segmentation=replace(base.joint_segmentation, learning_rate=1e-4),
    )
    # Both control arms use the default OSR scope.
    return {key: value for key, value in asdict(config).items() if key != "osr_scope"}


def prepare(output: Path, precision: Precision = Precision.FP32) -> None:
    templates = repository_root() / "configs"
    output.mkdir(parents=True, exist_ok=False)
    for suffix in ("", "-smoke"):
        gbachd = read_object(templates / f"gbachd-longtail{suffix}.json")
        controls = (
            gbachd,
            mth_control(templates / f"mth{suffix}.json"),
        )
        for template in controls:
            control = {**template, "precision": precision}
            config = parse_reference_config(control)
            for ranks in (2, 4):
                config.validate_world_size(ranks, "joint_segmentation", "refreshed_recognition")
            write_json(output / f"{config.task}{suffix}.json", control)
            for name, scope in (("count", OSRScope.COUNT_MISMATCH), ("local", OSRScope.LCS_LOCAL)):
                write_json(
                    output / f"{config.task}-{name}{suffix}.json", {**control, "osr_scope": scope}
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New configuration directory")
    parser.add_argument(
        "--precision",
        type=Precision,
        choices=(Precision.FP32, Precision.BF16),
        default=Precision.FP32,
        help="Precision for training updates (default: fp32)",
    )
    args = parser.parse_args()
    prepare(args.output, args.precision)


if __name__ == "__main__":
    main()
