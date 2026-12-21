"""Command dispatch without importing model runtimes for top-level help."""

import argparse
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import cast


@dataclass(frozen=True)
class Command:
    module: str
    description: str


WORKFLOWS = {
    "ocr": Command("kesar.cli.ocr", "Export, predict or score OCR pairs, or run a six-stage study"),
    "prepare": Command("kesar.cli.prepare", "Prepare TKH/MTH/GBACHD benchmark manifests"),
    "prepare-custom": Command(
        "kesar.cli.prepare_custom", "Prepare validated manifests for a custom corpus"
    ),
    "segment": Command("kesar.cli.segmentation", "Train T1/T3, evaluate or export a baseline"),
    "recognize": Command(
        "kesar.cli.recognition", "Continue B1/B2 recognition from verified source weights"
    ),
    "joint": Command(
        "kesar.cli.joint", "Refine a B2 pair with SKE or OSR and refresh recognition (T5/T6)"
    ),
    "pretrain-recognition": Command(
        "kesar.cli.source_recognition", "Train and verify supervised source-only T2 recognition"
    ),
}
RESEARCH = {
    "study-recognition": Command(
        "kesar.experiments.recognition", "Run the MTH/GBACHD B1/B2 recognition queue"
    ),
    "study-segmentation": Command("kesar.experiments.segmentation", "Run the MTH/GBACHD B1 study"),
    "study-ocr": Command("kesar.experiments.study", "Run B0-B3 recognition experiments"),
    "diagnose-scale": Command(
        "kesar.diagnostics.scale", "Compare inference profiles on frozen weights"
    ),
    "evaluate-decoder": Command(
        "kesar.diagnostics.decoder", "Verify decoder changes against frozen maps"
    ),
    "audit-errors": Command("kesar.diagnostics.errors", "Audit segmentation errors"),
    "audit-recognition": Command(
        "kesar.diagnostics.complete_recognition", "Audit completed OCR and all raw character crops"
    ),
    "select-recognition": Command(
        "kesar.diagnostics.recognition_selection", "Select completed T4 epochs by full-line 1-NED"
    ),
    "probe-decoder": Command("kesar.diagnostics.probes", "Investigate decoder hypotheses"),
    "benchmark": Command(
        "kesar.diagnostics.throughput", "Measure pseudo-label pipeline throughput"
    ),
    "summarize": Command("kesar.experiments.reporting", "Summarize a completed training run"),
    "watch": Command("kesar.experiments.watch", "Report Linux study health without modifying it"),
}
COMMANDS = {**WORKFLOWS, **RESEARCH}


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch a command; argv=None follows normal console-entry semantics."""
    arguments = list(sys.argv[1:] if argv is None else argv)
    # Retain the original names for the current OCR workflow.
    if arguments and arguments[0].startswith("reference-"):
        arguments = ["ocr", arguments[0].removeprefix("reference-"), *arguments[1:]]
    if not arguments or arguments[0] not in COMMANDS:
        research = "\n".join(f"  {name:<22} {item.description}" for name, item in RESEARCH.items())
        parser = argparse.ArgumentParser(
            prog="kesar",
            description="Knowledge-enhanced historical document OCR",
            usage="kesar [-h] COMMAND ...",
            formatter_class=argparse.RawDescriptionHelpFormatter,
            epilog=f"Research and maintenance commands\n{research}\n\nRun kesar COMMAND --help for details.",
        )
        commands = parser.add_subparsers(
            dest="command", title="Core workflows", metavar="COMMAND", required=True
        )
        for name, command in WORKFLOWS.items():
            commands.add_parser(name, help=command.description, add_help=False)
        parser.parse_args(arguments)
        return
    command = COMMANDS[arguments[0]]
    entrypoint = cast(Callable[[Sequence[str]], None], import_module(command.module).main)
    entrypoint(arguments[1:])
