"""Re-evaluate the selected checkpoints in a separate process."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch

import kesar
from kesar.artifacts.provenance import source_digest
from kesar.artifacts.serialization import file_hash, object_mapping, text_value
from kesar.data.manifests import read_pages, write_pages


def verify(run: Path, output: Path, device: str) -> dict[str, object]:
    report = object_mapping(json.loads((run / "verification.json").read_text()), "verification")
    identity = object_mapping(report["run_identity"], "run identity")
    if (
        report["passed"] is not True
        or identity["schema"] != "reference-v1"
        or identity["source_sha256"] != source_digest()
    ):
        raise ValueError(
            "Delivery verification requires a completed reference run for the installed source"
        )
    config = object_mapping(identity["config"], "configuration")
    limits = object_mapping(config["page_limits"], "page limits")
    limit = limits["validation"]
    if limit is not None and not isinstance(limit, int):
        raise ValueError("Validation page limit must be an integer or null")
    task = Path(text_value(identity["task"], "task directory"))
    pages = read_pages(task / "target_val.jsonl")[:limit]
    output.mkdir(parents=True, exist_ok=False)
    images = [page.image_path for page in pages]
    prediction_path = output / "predictions.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kesar.cli",
            "reference-predict",
            "--run",
            str(run),
            "--images",
            *images,
            "--output",
            str(prediction_path),
            "--device",
            device,
        ],
        check=True,
    )
    actual = [
        object_mapping(json.loads(line), "prediction")
        for line in prediction_path.read_text().splitlines()
    ]
    expected = [
        object_mapping(json.loads(line), "saved prediction")
        for line in (run / "validation_predictions.jsonl").read_text().splitlines()
    ]
    if len(actual) != len(pages) or len(expected) != len(pages):
        raise ValueError("Standalone inference did not cover every validation page exactly once")
    for page, before, after in zip(pages, expected, actual):
        if (
            before["page_id"] != page.page_id
            or after["page_id"] != Path(page.image_path).name
            or before["lines"] != after["lines"]
        ):
            raise ValueError(
                f"Standalone inference differs from training-time validation: {page.page_id}; inspect {prediction_path}"
            )
    manifest = output / "validation.jsonl"
    write_pages(manifest, pages)
    metrics_path = output / "metrics.json"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "kesar.cli",
            "reference-evaluate",
            "--run",
            str(run),
            "--manifest",
            str(manifest),
            "--output",
            str(metrics_path),
            "--device",
            device,
        ],
        check=True,
    )
    if json.loads(metrics_path.read_text()) != report["validation"]:
        raise ValueError("Independent evaluation differs from the completed training report")
    result: dict[str, object] = {
        "passed": True,
        "source_sha256": source_digest(),
        "script_sha256": file_hash(Path(__file__)),
        "run_verification_sha256": file_hash(run / "verification.json"),
        "module_path": kesar.__file__,
        "torch": str(torch.__version__),
        "device": device,
        "pages": len(pages),
        "predictions_exact": True,
        "metrics_exact": True,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", required=True)
    args = parser.parse_args()
    print(json.dumps(verify(args.run.resolve(), args.output.resolve(), args.device)), flush=True)


if __name__ == "__main__":
    main()
