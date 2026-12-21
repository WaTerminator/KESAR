# 🤝 Contributing

Use Python 3.11 or 3.12 and install the checkout into a project virtual environment
with `python -m pip install -e '.[dev]'`. Runtime installation options are in
[Usage](docs/USAGE.md).

## ✅ Before submitting a change

From an editable checkout, run the CPU checks on Linux.

```bash
bash scripts/check_cpu.sh
```

The script runs Ruff, mypy, the CPU tests, the reasoning example and an
independent regeneration of the benchmark configurations. Use
`python -m pytest -q` for the full suite when the local inputs and hardware
are available.

Use `python -m ruff check --fix .` and `python -m ruff format .` to apply the
repository's formatting and import policy. Direct dependencies and tool versions
belong in `pyproject.toml`. The research locks record the Linux environments for
[CUDA 12.4 and 12.8](docs/USAGE.md#-gpu-environment-and-budgets).

The default tests require no downloaded weights. A local prepared-data test skips
when its manifests are absent. The CPU script excludes `gpu` and `data` marks.
For neural training changes, also run the relevant utilities under
`tools/validation/` on real inputs; document devices, precision and artifact paths.
A CPU pass alone does not establish distributed training correctness.

## 🧩 Design rules

- Keep domain calculations in small typed functions. Use immutable records for
  structured inputs and results; use classes where model/runtime state requires them.
- Keep model training, knowledge reasoning, I/O and experiment scheduling separate.
  The installed package must not import repository scripts, tests or tools.
- `data` must not import models or training; `inference` must not import training.
  Core and training modules must not import CLI, experiments or diagnostics.
  These boundaries are tested.
- Put reusable behavior in `src/kesar/`. Compatibility scripts only forward to
  package entry points. Validation utilities belong in `tools/validation/`.
- Use English comments and docstrings. Explain algorithm assumptions and rejection
  behavior near the implementation. Do not add abstractions without a concrete use.
- Raise contextual errors for invalid inputs and inconsistent artifacts. Do not
  silently substitute checkpoints, annotations, decoder profiles or configurations.

The [architecture guide](docs/ARCHITECTURE.md) describes module dependencies.
See the [method notes](docs/METHOD.md) and [validation protocol](docs/RESULTS.md)
for the research assumptions.

## 🧪 Research changes and artifact integrity

Separate numerical changes from mechanical refactors. For an algorithm change,
add a focused regression or independent reference that can reject a wrong result.
For a structural change, compare existing predictions or parameter updates when
moving execution-critical code. Do not write tests that merely restate an implementation.

Target-domain character ground truth must not enter training or model selection.
Keep validation and test use explicit. Synthetic fixtures and smoke runs prove
execution, not model quality. Name any extension to the paper's algorithm and
record its assumptions separately.

A source move changes the run identity even when outputs are equal. Never edit
old verification reports, relax identity checks or relabel a checkpoint to make
an incompatible run resumable. A derived evaluation must record the original
training identity, the current evaluator identity and the checks actually run.

Keep private data, credentials, machine-specific paths, experiment logs and
large generated files out of commits and issues. For research changes, report
the configuration, data split, code revision, runtime and evaluation scope.
Use a small synthetic example when reporting a bug.
