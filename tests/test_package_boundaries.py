"""Keep reusable algorithms independent of command and experiment orchestration."""

import ast
import importlib
import importlib.util
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import kesar
from kesar.artifacts.provenance import repository_root
from kesar.cli import COMMANDS, main


def test_every_package_module_imports_without_repository_scripts() -> None:
    for module in pkgutil.walk_packages(kesar.__path__, kesar.__name__ + "."):
        if not module.name.endswith(".__main__"):
            importlib.import_module(module.name)


def test_library_dependencies_respect_module_boundaries() -> None:
    source = repository_root() / "src/kesar"
    lower_layers = {
        "types",
        "geometry",
        "evaluation",
        "reasoning",
        "data",
        "models",
        "runtime",
        "artifacts",
        "inference",
    }
    forbidden = {"cli", "diagnostics", "experiments", "legacy"}
    for path in source.rglob("*.py"):
        layer = path.relative_to(source).parts[0].removesuffix(".py")
        modules: list[str] = []
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                modules.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.level == 0, f"Use explicit package imports: {path}:{node.lineno}"
                modules.append(node.module)
        for module in modules:
            assert module.split(".")[0] not in {"scripts", "tools", "tests"}, (path, module)
            if not module.startswith("kesar."):
                if layer == "reasoning":
                    assert module.split(".")[0] not in {"torch", "torchvision"}, (path, module)
                continue
            dependency = module.split(".")[1]
            if layer in lower_layers | {"training"}:
                assert dependency not in forbidden, (path, module)
            if layer in lower_layers:
                assert dependency != "training", (path, module)
            if layer == "data":
                assert dependency not in {"models", "runtime", "inference"}, (path, module)
                if dependency == "artifacts":
                    assert module == "kesar.artifacts.serialization", (path, module)
            if layer == "reasoning":
                assert dependency in {"types", "geometry", "reasoning"}, (path, module)


@pytest.mark.parametrize("name", COMMANDS)
def test_all_public_commands_parse_help_without_data(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    entrypoint = importlib.import_module(COMMANDS[name].module).main
    with pytest.raises(SystemExit) as stopped:
        entrypoint(["--help"])
    assert stopped.value.code == 0
    assert "usage:" in capsys.readouterr().out


@pytest.mark.parametrize("name", ("reference-smoke", "reference-predict"))
def test_reference_command_names_remain_available(
    name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([name, "--help"])
    assert stopped.value.code == 0
    assert ("--run" if "predict" in name else "--task") in capsys.readouterr().out


def test_removed_workflows_are_not_exposed(capsys: pytest.CaptureFixture[str]) -> None:
    assert importlib.util.find_spec("kesar.legacy") is None
    for name in ("legacy", "smoke", "train", "predict", "evaluate"):
        with pytest.raises(SystemExit) as stopped:
            main([name, "--help"])
        assert stopped.value.code == 2
        assert "invalid choice" in capsys.readouterr().err


def test_top_level_help_does_not_import_model_runtime(tmp_path: Path) -> None:
    program = """
import sys
from kesar.cli import main
try:
    main(['--help'])
except SystemExit as stopped:
    assert stopped.code == 0
assert 'torch' not in sys.modules
assert 'kesar.training.engine' not in sys.modules
"""
    subprocess.run(
        [sys.executable, "-c", program],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(repository_root() / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
