import json
from pathlib import Path

import pytest

from kesar.artifacts.provenance import source_digest
from kesar.training.recipes import Recipe
from kesar.training.validation import require_smoke


def test_smoke_gate_requires_same_recipe_task_and_correctness_source(tmp_path: Path) -> None:
    path = tmp_path / "verification.json"
    digest = source_digest()
    report: dict[str, object] = {
        "passed": True,
        "source_sha256": digest,
        "recipe": "B2",
        "correctness_checks": {"passed": True, "source_sha256": digest},
        "run_identity": {"task": str(tmp_path.resolve())},
    }
    path.write_text(json.dumps(report))
    require_smoke(path, tmp_path, Recipe.B2)
    with pytest.raises(ValueError, match="recipe and task"):
        require_smoke(path, tmp_path, Recipe.B3)
    with pytest.raises(ValueError, match="recipe and task"):
        require_smoke(path, tmp_path / "another_dataset", Recipe.B2)
    report["correctness_checks"] = {"passed": True, "source_sha256": "stale checks"}
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="current source"):
        require_smoke(path, tmp_path, Recipe.B2)
