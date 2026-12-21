#!/usr/bin/env bash
# Run from an editable checkout with the development dependencies installed.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT

python -m ruff check .
python -m ruff format --check .
python -m mypy src/kesar scripts tools examples
python -m pytest -q -m 'not gpu and not data'
python examples/reasoning.py
python -m tools.prepare_joint_configs --output "$scratch/configs"
checksums="$PWD/configs/joint/SHA256SUMS"
(cd "$scratch/configs" && sha256sum --check --strict "$checksums")
