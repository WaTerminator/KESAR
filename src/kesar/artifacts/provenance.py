"""Source identity and explicit access to checkout-only resources."""

import subprocess
from hashlib import sha256
from pathlib import Path


def source_digest() -> str:
    root = Path(__file__).resolve().parents[1]
    digest = sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(str(path.relative_to(root)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def repository_root() -> Path:
    """Locate this source checkout; installed wheels have no repository root."""
    root = Path(__file__).resolve().parents[3]
    if not (root / "pyproject.toml").is_file() or not (root / "src/kesar").is_dir():
        raise RuntimeError(
            "This operation requires a KESAR source checkout (configs, tests and tools). "
            "Install the checkout with pip install -e '.[dev]' and retry."
        )
    return root


def repository_revision() -> str:
    """Read the checkout revision independently of the caller's directory."""
    root = repository_root()
    if not (root / ".git").exists():
        raise RuntimeError(f"Training and study tracking require a Git clone of KESAR: {root}")
    try:
        result = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as error:
        raise RuntimeError(f"Git is required to identify the KESAR checkout: {root}") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Cannot read Git HEAD in {root}: {error.stderr.strip()}") from error
    return result.stdout.strip()
