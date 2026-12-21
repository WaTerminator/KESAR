# 🧩 Architecture

KESAR is an installable `src`-layout Python package built around immutable domain records, pure functional reasoning modules, and provenance-checked distributed training stages.

## 📦 Module ownership

| Package | Owns | Key interfaces |
| --- | --- | --- |
| `types`, `geometry`, `character_geometry` | Domain records, coordinate geometry, canonical 4-vertex quadrilaterals, masks and crops | `PageRecord`, `Box`, `Quadrilateral`, `CharacterGeometry`, `PseudoPage` |
| `reasoning` | Pure Python/NumPy SKE, ABM and full-coverage OSR algorithms | `submitted_structure`, `revise_structure`, `anchor_preserving_match`, `abductive_match`, `solve_recombination` |
| `data` | Benchmark & custom corpus preparation, manifests, vocabulary, augmentation and Gaussian target rendering | `prepare_data`, `prepare_custom_task`, `read_training_data`, `PreparedTask`, `Vocabulary`, `SegmentationDataset`, `CharacterDataset` |
| `models` | Segmentation and character recognition networks | `Segmenter`, `Recognizer`, `Initialization` |
| `inference` | Score maps, decoder profiles, line/character decoding and unified model bundle loading | `DecodeConfig`, `read_profile`, `segment_image`, `decode_lines`, `predict_page`, `load_inference_bundle`, `export_bundle`, `load_portable_bundle` |
| `training` | OHEM losses, logit adjustment, sampling, recoverable DDP engine, teacher snapshots and workflows | `train_distributed_stage`, `distributed_pseudo_snapshot`, `run_segmentation`, `run_recognition`, `run_reference_training` |
| `runtime` | Determinism, parameter EMA, GPU occupancy locks, DDP collectives and mixed precision | `DistributedContext`, `distributed_session`, `ParameterEMA`, `gpu_processes` |
| `artifacts` | Serialization, checkpoint identities, explicit/staged epoch selection and weight handoff | `CheckpointIdentity`, `source_digest`, `inspect_segmentation_source`, `inspect_epoch_segmentation_source` |
| `diagnostics` | Complete-page / raw-crop recognition audits, residual attribution, scale/decoder comparisons | `complete_recognition`, `recognition_selection`, `reuse`, `scale`, `decoder` |
| `experiments` | Separate task queues, stage-prefix reuse, read-only monitoring and summaries | `segmentation`, `recognition`, `study`, `watch`, `reporting` |
| `cli` | Command-line dispatch without importing PyTorch on `--help` | `kesar` / `python -m kesar` |

```mermaid
flowchart TD
    CLI["CLI (kesar)"] --> Study["Experiments & Diagnostics"]
    CLI --> Train["Training Workflows (segment / recognize / ocr)"]
    CLI --> Custom["Dataset Prep (prepare / prepare-custom)"]
    Study --> Train
    Train --> Engine["DDP Epoch Engine + ParameterEMA"]
    Train --> Teacher["Frozen Teacher Snapshots"]
    Teacher --> Infer["Inference + Neural Models"]
    Teacher --> Rules["SKE / ABM / OSR Reasoning"]
    Engine --> Data["Datasets + Quadrilateral Targets"]
    Custom --> Data
    Rules --> Domain["Immutable Domain Records + Geometry"]
    Infer --> Domain
    Train --> Artifacts["Immutable Checkpoints + Provenance"]
```

## 🔗 Strict dependency layering

[`tests/test_package_boundaries.py`](../tests/test_package_boundaries.py) enforces architectural layering on every test run:

1. **`reasoning` is framework-free**: imports only `types`, `geometry`, and `reasoning` (never `torch`, `torchvision`, `data`, `models`, or `training`).
2. **`data` is model-free**: depends only on domain/geometry types and `kesar.artifacts.serialization` (never `models`, `runtime`, `inference`, or `training`).
3. **`inference` is training-free**: loads verified artifacts and runs forward decoding without importing `training`.
4. **Core library isolation**: nothing in `src/kesar/{types,geometry,evaluation,reasoning,data,models,runtime,artifacts,inference,training}` may import `cli`, `diagnostics`, `experiments`, `scripts`, `tools`, or `tests`.
5. **Fast CLI dispatch**: `kesar --help` resolves subcommands lazily without importing PyTorch or CUDA runtimes.

## 🔁 Training, delivery and deployment

[Data preparation](../src/kesar/data/tasks.py) owns partition integrity and the training vocabulary. [Training inputs](../src/kesar/training/inputs.py) check the exact subset for each workflow, including image hashes distributed across ranks. Target character annotations cannot enter the training subsets. The source-only recognizer uses the shared vocabulary and opens only source images.

The [recipe plan](../src/kesar/training/recipes.py) determines which teachers and settings a stage actually uses. Smoke checks compare these settings. The [epoch engine](../src/kesar/training/engine.py) keeps the schedule horizon separate from the execution ceiling. It publishes a checkpoint before updating the progress pointer. Recovery checks the training identity, optimizer and precision state, model roles and rank-specific random generators.

[Stage loading](../src/kesar/artifacts/weights.py) checks the recorded checkpoint policy, epoch and digest. New runs hand off the last epoch of each block. Earlier validation maxima remain diagnostic. Historical runs retain their original selection policy.

[Joint training](../src/kesar/training/joint_stages.py) stores each T5/T6 cycle under its own [round path](../src/kesar/artifacts/joint.py), including pseudo-labels, progress and checkpoints. [Independent replay](../src/kesar/diagnostics/joint.py) loads the frozen parent, then replaces one model at each boundary and checks the model digests, predictions and metrics. Inference loads the final pair directly.

[Portable export](../src/kesar/inference/portable.py) retains inference parameters, model origin, decoder and vocabulary. It omits optimizer state and absolute training paths. [Prediction and scoring](../src/kesar/inference/export.py) record the effective decoder and input and output hashes alongside the original JSONL or metrics format. They require neither a Git checkout nor the training corpus.
