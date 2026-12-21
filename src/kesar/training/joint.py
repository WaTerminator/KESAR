"""Continue a delivered B2 pair without opening an old optimizer or training directory for writing."""

import json
import random
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import torch

from kesar.artifacts.joint import joint_stage_paths, recorded_rounds
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import configuration_digest, number, text_value, write_json
from kesar.artifacts.weights import stage_artifacts
from kesar.data.augmentation import CharacterAugmentation
from kesar.data.datasets import CharacterCache
from kesar.data.images import read_rgb
from kesar.inference.bundles import load_reference_bundle
from kesar.inference.page import predict_page
from kesar.runtime.determinism import configure_runtime
from kesar.runtime.distributed import DistributedContext, gather_objects, synchronize
from kesar.training.config import ReferenceConfig
from kesar.training.inputs import initialize_run, load_training_inputs, training_pages
from kesar.training.joint_parent import JointParent, joint_identity
from kesar.training.joint_stages import train_joint_stages
from kesar.training.recipes import Recipe
from kesar.training.stages import shared_character_cache


def run_joint(
    task: Path,
    output: Path,
    config: ReferenceConfig,
    parent: JointParent,
    recipe: Recipe,
    context: DistributedContext,
    checked: dict[str, object],
    correctness: dict[str, object],
) -> dict[str, object]:
    """Alternate T5 and T6 from the delivered weights or resume this run at an epoch boundary."""
    if output.resolve().is_relative_to(parent.directory) or output.resolve().is_relative_to(
        task.resolve()
    ):
        raise ValueError(
            f"Choose a separate joint run outside the parent and prepared task: {output}"
        )
    if (output / "verification.json").exists():
        raise FileExistsError(f"Joint run already completed: {output}")
    started = perf_counter()
    identity = joint_identity(task, config, parent, recipe, context)
    if identity != checked:
        raise ValueError("Joint inputs changed after checking the training plan")
    code_hash = text_value(identity["source_sha256"], "joint source")
    configure_runtime()
    torch.manual_seed(config.seed)
    random.seed(config.seed)
    data = training_pages(
        load_training_inputs(task, output, identity), config.page_limits, context, "recognition"
    )
    bundle = parent.bundle
    if data.vocabulary != bundle.vocabulary:
        raise ValueError("Joint training vocabulary and parent weights differ")
    if context.primary:
        initialize_run(task, output, identity)
        parent.copy_to(output / "pretrained")
    synchronize(context)

    source_path = output / "cache/source_train"
    samples = shared_character_cache(data.source_train, (), data.vocabulary, source_path, context)
    source_cache = CharacterCache(
        source_path, len(samples.labels), CharacterAugmentation.SOURCE, samples.provenance_sha256
    )
    decode = bundle.origin.recorded_decode
    data_hash = configuration_digest(
        {"files": identity["data_files"], "page_limits": asdict(config.page_limits)}
    )
    result = train_joint_stages(
        output,
        config,
        recipe,
        context,
        data,
        bundle.segmenter.to(context.device),
        bundle.recognizer.to(context.device),
        decode,
        source_cache,
        data_hash,
        code_hash,
    )
    replay = False
    if context.primary:
        saved = load_reference_bundle(output, context.device)
        first = data.target_val[0]
        replay = (
            predict_page(
                first.page_id,
                read_rgb(first.image_path),
                saved.segmenter,
                saved.recognizer,
                saved.vocabulary,
                context.device,
                saved.origin.recorded_decode,
            )
            == result.predictions[0]
        )
    checks = {
        "saved_models_reproduce_prediction": gather_objects(replay, context)[0],
        "validation_has_predictions": number(
            result.validation["predicted_lines"], "predicted lines"
        )
        > 0,
    }
    if source_digest() != code_hash:
        raise RuntimeError("Implementation changed during joint training")
    report: dict[str, object] = {
        "passed": all(checks.values()),
        "recipe": recipe.value,
        "checks": checks,
        "run_identity": identity,
        "stage_artifacts": stage_artifacts(output, joint_stage_paths(recorded_rounds(identity))),
        "comparisons": result.comparisons,
        "validation": result.validation,
        "source_sha256": code_hash,
        "session_elapsed_seconds": perf_counter() - started,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    if context.primary:
        if correctness:
            report["correctness_checks"] = correctness
        write_json(output / "verification.json", report)
        print(
            json.dumps(
                {
                    "event": "joint_complete",
                    "passed": report["passed"],
                    "validation": result.validation,
                }
            ),
            flush=True,
        )
    synchronize(context)
    return report
