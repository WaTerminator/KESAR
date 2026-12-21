# 📖 Using KESAR

Choose [inference](#-inference-from-a-trained-pair) if you already have weights. To start without data or weights, follow the [CPU training example](#-train-on-a-small-corpus). The same stages apply to [your own pages](#-use-your-own-pages) and [benchmark data](#-benchmark-data-and-gpus). Run the Bash blocks for your workflow in order in one shell. Continue only after each command succeeds.

## 🔎 Inference from a trained pair

### 📦 Install for prediction

Use Python 3.11 or 3.12 on Linux. Build a wheel from this checkout for the [three-round models](MODELS.md). Start with an empty `dist/` directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip wheel --no-deps . --wheel-dir dist
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install dist/kesar-*.whl
kesar ocr --help
```

The [editable installation](../README.md#-quick-start) works too. No Git checkout, parent run, training data or ImageNet download is required to use a bundle.

### 📤 Export or load

If you have a completed B1/B2 recognition run, set `run` to its directory. For the example below that is `runs/mini/b2`. A completed T5/T6 research pair also works. Export reads the verified run on CPU. An optional `--profile` selects a different deployment decoder for the same task.

```bash
run=runs/mini/b2
kesar ocr export --run "$run" --output artifacts/model
```

Copy the whole `artifacts/model/` directory. If you received a bundle, put it at that path and skip the export. It contains `weights.pt`, `vocabulary.json` and `manifest.json`. Only the inference tensors are exported. The manifest records the original and deployment decoders, stages, selected epochs, student or EMA roles and hashes. A legacy run with `checkpoint_indexed: false` lacks a training-time digest index. Its new hashes describe the files available at export. Hashes detect accidental changes and cannot establish who supplied a bundle.

### 🔤 Predict and score

Pass exactly one of `--bundle artifacts/model` and `--run "$run"`. Replace the example paths with your image and prepared line-annotated split. Use a fresh output name each time. The model expects upright vertical columns ordered from right to left. Each input image needs a unique filename.

```bash
kesar ocr predict --bundle artifacts/model --device cpu \
  --images data/mini/target-006.png --output artifacts/predictions.jsonl
kesar ocr evaluate --bundle artifacts/model --device cpu \
  --manifest data/prepared/custom/target_val.jsonl --output artifacts/metrics.json
```

Prediction uses only pixels and outputs a page ID, line polygons, character boxes, text and probabilities. Evaluation verifies image bytes, decoded pixels and dimensions. It needs one annotated split with distinct page IDs and pixel content. Update image paths in a separate evaluation manifest if the images move. Never edit the inputs of an existing training run.

Both commands write `<output>.manifest.json` with the model, effective decoder, input hashes and output hashes. Evaluation saves `artifacts/metrics.json.predictions.jsonl` too. To recalculate line F1 and page CER without another forward pass, run the following in the same directory.

```bash
python - <<'PY'
import json
from pathlib import Path
from kesar.artifacts.predictions import read_predictions
from kesar.artifacts.serialization import file_hash
from kesar.data.manifests import read_pages
from kesar.evaluation import evaluate_pages

report = json.loads(Path("artifacts/metrics.json.manifest.json").read_text())
pages = Path("data/prepared/custom/target_val.jsonl")
predictions = Path("artifacts/metrics.json.predictions.jsonl")
assert file_hash(pages) == report["manifest_sha256"]
assert file_hash(predictions) == report["predictions_sha256"]
scores = evaluate_pages(read_pages(pages), read_predictions(predictions), report["iou_threshold"])
assert scores == json.loads(Path("artifacts/metrics.json").read_text())
print(scores)
PY
```

These are derived scores. The [evaluation protocol](RESULTS.md#-evaluation-protocol) describes how reference lines are used for the separate recognition diagnostic.

## 🌱 Train on a small corpus

Start from a **Git clone** with the [editable development installation](../README.md#-quick-start). Run from its root. Training records the Git revision and package source digest. If you downloaded the source archive, initialize a local Git repository and commit the extracted source before adding data or installing the package. That revision identifies your local snapshot.

Each smoke command runs the checkout's static checks and tests before real model updates. Allow 25 GiB for the B2 example and 11 GiB per optional joint arm, including smoke. Keeping all three joint arms and the optional B1 run took about 57 GiB. Reserve extra space for the Python environment, temporary files and exports.

### 📝 Prepare the example

The [generator](../examples/mini_corpus.py) draws 96×96 pages without fonts. The source has 48 training pages and 3 validation pages containing 口 and 十. The target has 6 training pages and 3 validation pages. Each contains a 田 between two source characters. Target labels describe lines only. This exercises unseen-character propagation with randomly initialized CPU models and no weight downloads. It is an engineering check on simple patterns.

```bash
python examples/mini_corpus.py --output data/mini
python -m kesar prepare-custom --task custom \
  --source data/mini/source.jsonl --target data/mini/target.jsonl \
  --output data/prepared

launch=(python -m kesar)
device=cpu
task=data/prepared/custom
profile=data/mini/profile.json
smoke=data/mini/smoke.json
formal=data/mini/formal.json
work=runs/mini
```

### 📐 Train T1 and T3

T1 learns segmentation from source characters. T3 uses SKE to turn target lines and teacher maps into character-level supervision. The smoke inputs are limited. Full training uses all prepared training and validation pages. Both use the same small profile.

```bash
seg=(--device "$device" --task "$task" --profile "$profile")
"${launch[@]}" segment smoke "${seg[@]}" --config "$smoke" --output "$work/seg-smoke"
"${launch[@]}" segment evaluate --device "$device" \
  --run "$work/seg-smoke" --output "$work/seg-smoke/delivery"

train_seg=(segment train "${seg[@]}" --config "$formal" \
  --verified-smoke "$work/seg-smoke/verification.json" --output "$work/seg" --validate-every 2)
"${launch[@]}" "${train_seg[@]}" --stop-after-epoch 2
"${launch[@]}" "${train_seg[@]}" --stop-after-epoch 3
"${launch[@]}" segment evaluate --device "$device" \
  --run "$work/seg" --output "$work/seg/delivery"
```

The two training commands extend T3 from epoch 2 to 3 without repeating T1 or rescaling the 63-epoch schedule. Specify the intended endpoint in advance. The final epoch of each block is always validated. Repeat an interrupted command with the original source, config, task, precision, process count, device type and validation interval. Only increase the T3 ceiling before delivery. An independent evaluation in `<run>/delivery` verifies the saved predictions and closes the run to further training.

### 🔤 Train T2 for B2

T2 uses only source character crops. Use the formal config with explicit source limits for its smoke run. The separate general smoke config includes target pages. Keep the full T2 batch and recipe unchanged. When the source has fewer characters than the configured batch, sampling repeats crops.

```bash
source_args=(--device "$device" --task "$task" --config "$formal")
"${launch[@]}" pretrain-recognition smoke "${source_args[@]}" \
  --source-pages 16 --validation-pages 2 --output "$work/t2-smoke"
"${launch[@]}" pretrain-recognition evaluate --device "$device" \
  --run "$work/t2-smoke" --output "$work/t2-smoke/delivery"
"${launch[@]}" pretrain-recognition train "${source_args[@]}" \
  --verified-smoke "$work/t2-smoke/verification.json" --output "$work/t2"
"${launch[@]}" pretrain-recognition evaluate --device "$device" \
  --run "$work/t2" --output "$work/t2/delivery"
```

### ✅ Select and verify the segmenter

New runs pass the last completed epoch of each block to the next stage. Earlier validation maxima are diagnostic. Historical runs keep their recorded selection policy. For a planned diagnostic using a specific T3 checkpoint, set `--segmentation-epoch` consistently throughout the parent chain and use fresh output paths.

```bash
parent=("${seg[@]}" --segmentation-run "$work/seg")
"${launch[@]}" segment baseline "${parent[@]}" --output "$work/baseline"
"${launch[@]}" recognize verify "${parent[@]}" \
  --baseline "$work/baseline" --output "$work/reuse"
```

The baseline and independent replay cover the full validation split. They bind the chosen checkpoint and decoder. Inspect the selected epoch, validation detections and crop quality before proceeding on real documents.

### 🔤 Train and deliver T4

B2 reuses the delivered T2 and frozen T3 and learns from direct matches plus bounded ABM propagation. The training plan shows the effective teacher and settings. Check `recognition_coverage_by_epoch` in `verification.json` to see how many labels were direct, propagated or propagated onto source-unseen classes. These counts measure supervision. Use validation CER to assess recognition.

```bash
adapt=("${parent[@]}" --recipe B2 --recognition-run "$work/t2" \
  --verified-reuse "$work/reuse/verification.json")
"${launch[@]}" recognize smoke "${adapt[@]}" --config "$smoke" --output "$work/b2-smoke"
"${launch[@]}" recognize train "${adapt[@]}" --config "$formal" \
  --verified-smoke "$work/b2-smoke/verification.json" --output "$work/b2"
"${launch[@]}" recognize evaluate --device "$device" --profile "$profile" \
  --run "$work/b2" --output "$work/b2/delivery"
```

The completed `runs/mini/b2` is ready for [export and prediction](#-export-or-load). No separate installation is required in the checkout.

### 🔁 Joint optimization

For multi-GPU training, use the [benchmark configurations and commands](#-reproduce-the-joint-benchmarks). The CPU example below continues from a full B2 with its independent `delivery/verification.json`. Use the original prepared task, T3 run manifest and a fresh output directory for each recipe. The T4 template can contain unused T3 settings. The command checks the actual T3 geometry, mining, loss and EMA and the delivered T4 matching, grouping, EMA and calibration. It inherits the recorded decoder, copies the parent checkpoints and starts fresh optimizers from the selected evaluation parameters.

```bash
joint=(--device "$device" --task "$task" --recognition-run "$work/b2")
for recipe in B2 B3; do
  run="$work/joint-$recipe"
  "${launch[@]}" joint smoke "${joint[@]}" --recipe "$recipe" \
    --config "$smoke" --output "$run-smoke"
  "${launch[@]}" joint train "${joint[@]}" --recipe "$recipe" \
    --config "$formal" --verified-smoke "$run-smoke/verification.json" --output "$run"
  "${launch[@]}" joint evaluate --device "$device" --run "$run" --output "$run/delivery"
done
python -m kesar ocr export --run "$work/joint-B3" --output "$work/joint-model"
```

Set `joint_rounds` in both smoke and training configurations. The CPU tutorial runs two rounds with two training epochs per block. The benchmark presets run three rounds with 10 T5 and 25 T6 epochs per round. Configurations that omit the field retain the original one-round layout. Repeat an interrupted training command with unchanged inputs, source and rank count to resume from the last committed epoch.

The [alternating loop](METHOD.md#-joint-optimization) uses SKE refresh in B2 and OSR in B3. T6 refreshes recognition with ABM in both arms. Every new T5 starts from the previous segmenter and uses the incoming recognizer for OSR. Every T6 uses the segmenter just trained in that round.

The top-level JSON field `osr_scope` defaults to `"all_lines_v1"`. To preserve SKE boundaries when the box count matches the transcription length, set `"osr_scope": "count_mismatch_v1"` in both smoke and training configurations. Use the same files for B2 and B3 in a fresh output directory. Only B3 consumes this setting. The comparison report records the scope and checks that eligible equal-count lines retain their boxes at the first refresh when this option is enabled.

For [LCS-guided local repairs](METHOD.md#-oversegmentation-and-recombination), set `osr_scope` to `lcs_local_v1` in both files. This searches short mismatched spans even when their parent line has equal counts. An infeasible span can retain a count discrepancy. When comparing a paired B2 and local B3, the first-refresh check reconstructs the windows and verifies the original geometry outside them.

T5 scores OSR candidates in batches across lines of one page. The recognizer normalizes over its full vocabulary before returning the transcript columns for each line. SKE refresh, `count_mismatch_v1` and `lcs_local_v1` use up to `pseudo_workers` CPU threads per rank and queue at most twice that many pages. Lower `pseudo_workers` if host memory is tight. Full-line OSR caps the queue at two pages because it keeps crops for every eligible line.

T6 reuses the frozen segmenter's training boxes and grayscale crops **within a round**. Budget about 9 KiB per candidate in temporary storage under the run directory, shared across ranks. Inputs are rebuilt for each new segmenter and after a restart. Every epoch runs the current recognizer and ABM to generate its own labels. Epoch caches and checkpoints are retained separately for each round.

In multi-round runs, `rounds/0001/`, `rounds/0002/`, … contain the two stages, pseudo-labels and caches. The independent replay in `delivery/verification.json` checks the frozen entry (`t3_t4`) and two pairs per round. For example, `round_0002_t5` pairs the second segmenter with the first recognizer. `round_0002_t6` uses both second-round models. A three-round run therefore has seven checks. The export always contains the last round's final pair, even when an earlier pair had lower validation CER.

For one completed multi-round run, compare the final pair with the end of round one. The report also measures the change across each block on the same validation pages. Extra rounds add training steps, so this measures progress within a run without isolating the effect of alternating more frequently.

```bash
python -m tools.analysis.compare_rounds --run "$work/joint-B3" --output "$work/rounds.json"
```

To compare recipes, run the paired comparison after both independent evaluations. It checks the common baseline, dataset, effective teachers, update counts, handoffs and first-epoch masks. The five pairs include the parent and the **last round** of each arm. By then the incoming recognizers can differ between arms. For each contrast, the report resamples paired pages and subtracts the first model's score from the second. Lower CER favors the second model. See the [evaluation protocol](RESULTS.md#-evaluation-protocol) for the limits of these intervals.

```bash
python -m tools.analysis.compare_joint --control "$work/joint-B2" \
  --osr "$work/joint-B3" --output "$work/joint-comparison.json"
```

#### 📊 Compare full-line and count-mismatch OSR

Start from the default `all_lines_v1` pair above. Reuse its B2 control and train one additional B3 with the same source revision. The following commands set only `osr_scope` in fresh copies of the two configurations.

```bash
python - "$smoke" "$formal" "$work" <<'PY'
import json
import sys
from pathlib import Path

smoke, train, work = map(Path, sys.argv[1:])
for mode, path in (("smoke", smoke), ("train", train)):
    config = json.loads(path.read_text())
    config["osr_scope"] = "count_mismatch_v1"
    with (work / f"count-{mode}.json").open("x") as out:
        print(json.dumps(config, indent=2), file=out)
PY

run="$work/joint-B3-count"
"${launch[@]}" joint smoke "${joint[@]}" --recipe B3 \
  --config "$work/count-smoke.json" --output "$run-smoke"
"${launch[@]}" joint train "${joint[@]}" --recipe B3 --config "$work/count-train.json" \
  --verified-smoke "$run-smoke/verification.json" --output "$run"
"${launch[@]}" joint evaluate --device "$device" --run "$run" --output "$run/delivery"
python -m tools.analysis.compare_joint --control "$work/joint-B2" \
  --osr "$work/joint-B3" --count-mismatch "$run" --output "$work/scope-comparison.json"
```

The three-run report adds seven paired contrasts. Its primary value is `restricted_final_minus_b3_final.cer`, the final page CER for count-mismatch OSR minus full-line OSR. A negative difference favors the restricted search. Compare `restricted_final_minus_b2_final.cer` to see whether searching mismatched lines also improves on SKE refresh alone.

`shared_lines` compares the reference lines matched by all three final-round T5 models at IoU ≥ 0.5. It excludes the frozen parent, missed lines and extra detections. Each arm keeps its T5 boxes during T6. With one output per box, `length_error` sums the absolute difference between predicted and reference lengths **per line**. This is the minimum number of edits forced by those lengths. [Text alignment](../src/kesar/diagnostics/recognition_residuals.py) counts insertions, deletions and substitutions. These counts describe strings and cannot locate missing characters on the page. Use complete page CER to assess the overall effect.

To exercise failure recovery, evidence checks and portable export against the CPU example, run the following from the checkout.

```bash
KESAR_JOINT_MINI="$work/joint-B3" python -m pytest -q tests/test_joint_training.py
```

### 🧪 Optional B1 comparison

B1 trains T2 inside its own run, then uses T4 direct matching on predicted lines with `K=1` and no propagation. It reuses the same verified segmentation choice. You can skip standalone T2 if you only need B1.

```bash
direct=("${parent[@]}" --recipe B1 --verified-reuse "$work/reuse/verification.json")
"${launch[@]}" recognize smoke "${direct[@]}" --config "$smoke" --output "$work/b1-smoke"
"${launch[@]}" recognize train "${direct[@]}" --config "$formal" \
  --verified-smoke "$work/b1-smoke/verification.json" --output "$work/b1"
"${launch[@]}" recognize evaluate --device "$device" --profile "$profile" \
  --run "$work/b1" --output "$work/b1/delivery"
```

Only ABM uses `abm_line_assignment` and `abm_objective`. Default B2 uses annotated target training lines and `K=4`. A B1 versus default B2 comparison changes both grouping and matching. Control grouping, T2 and T3 weights, training budget, loss, EMA and decoding before attributing a difference to propagation alone.

## 📂 Use your own pages

Supply UTF-8 JSON Lines with one page per row. Resolve `image` relative to its JSONL file or use an absolute path. Coordinates refer to the stored pixels. Store upright images with no EXIF rotation. Use unique page IDs across both domains. The default ID is the dataset and image filename. Provide a distinct `page_id` when filenames repeat.

Source pages need axis-aligned character boxes in half-open `[x0, y0, x1, y1]` coordinates and one Unicode codepoint per token. T1 also requires at least one usable line in the selected source validation pages for its detection metric. A corpus with only character boxes can still supply standalone T2.

```json
{"image":"source/001.png","page_id":"src/001","lines":[{"polygon":[[12,10],[44,10],[44,110],[12,110]],"text":"天地"}],"characters":[{"box":[14,12,42,55],"token":"天"},{"box":[14,60,42,105],"token":"地"}]}
```

Target training and validation pages contain line polygons and their complete transcriptions. The loader also accepts flat `points` and `transcription`. Nonempty target character annotations are rejected.

```json
{"image":"target/001.png","page_id":"tgt/001","lines":[{"points":[18,15,50,15,50,120,18,120],"transcription":"天玄"}]}
```

```bash
kesar prepare-custom --task my_corpus \
  --source data/raw/my_corpus/source.jsonl --target data/raw/my_corpus/target.jsonl \
  --validation-fraction 0.1 --output data/prepared
```

Explicit `"split": "val"` entries preserve your validation split. Otherwise each domain needs at least two training pages. A seeded page-hash split is deterministic and does not imply book-level independence. Use `--target-test test.jsonl` for separate held-out pages. Set `"annotated": false` for unlabeled test images and use `ocr predict`. Quantitative evaluation requires line annotations.

- Keep the preparation summary with its partitions. It lives in the task directory for custom corpora and one level above the tasks for official data. New summaries bind all six JSONL files and the vocabulary with SHA-256. Older manifests still undergo role, count, ID, pixel-overlap and vocabulary checks. Test pages supply only split metadata for these checks.
- The vocabulary comes from source and target **training** text, including source character tokens. It preserves punctuation and supplementary Unicode codepoints. A class missing from the source can enter through the target lines. A character missing from both training pools is outside the classifier vocabulary. Keep it in validation references and report errors as observed.
- The active validation and training subsets each need usable supervision. T2 inspects the shared vocabulary against training manifests and reads only source images. Choose smoke subsets containing the cases you need to test. Review `target_supervision` and `recognition_coverage` before extending a budget.
- Each crop cache binds both NumPy arrays to the inputs and preprocessing version. Preserve incompatible historical runs and choose a new output directory if a derived cache predates these checks. Completed models can run inference without the caches.

Copy [the formal template](../configs/default.json) and [the inference profile](../configs/inference/default.json). Set `task` in both to your prepared directory name. Make a separate smoke copy of the training config with positive `page_limits` and shorter budgets. Preserve the active stage settings and source/target batch proportions. Leave the formal limits at `null`. Use the formal config for standalone T2 smoke. Adjust the example's variables to your paths and use [the stage commands](#-train-t1-and-t3) with a budget appropriate to your data.

## 📚 Benchmark data and GPUs

Obtain [TKHMTH2200](https://drive.google.com/file/d/1JOFWYmiM2Ljcn1qJII2yHSGNA_0eouaj/view) and [GBACHD](https://iacc.pazhoulab-huangpu.com/dataset/41.html) from their providers. Follow the providers’ terms. The [dataset notes](DATA.md) list the original archive names, checksums, split sizes and overlap checks. Keep the files unmodified and arrange the extracted directories as follows.

```text
data/raw/TKHMTH2200/
  TKH/       MTH1000/       MTH1200/      # each contains img/, label_char/, label_textline/
data/raw/GBACHD/
  train/image/                            # labeled images from dataset.zip
  train/label.json
  test/                                   # images from dataset-2.zip (testa/)
```

Run the preparation command from a Git checkout with the tracked split files. It builds both task directories. Training uses only the task named on the command line.

```bash
kesar prepare --primary data/raw/TKHMTH2200 --gbachd data/raw/GBACHD \
  --old-splits resources/splits --duplicate-pairs resources/verified_duplicates.json \
  --output data/prepared/v2
```

Keep the tasks separate. Sixteen MTH test pages also occur in the GBACHD training split. Use MTH test only for frozen reporting. The GBACHD test archive has no annotations. Use its validation split for scores. The [results record](RESULTS.md) identifies historical training and selection settings.

### 💻 GPU environment and budgets

For the recorded Linux CUDA 12.4 environment, use the research lock file in a fresh virtual environment. The benchmark templates use BF16 and ImageNet initialization. The first load needs network access or pre-populated Torch and Hugging Face caches for the ResNet34 recognizer and ResNet50 encoder. An exported model is self-contained.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cu124.lock --extra-index-url https://download.pytorch.org/whl/cu124
python -m pip install -e '.[dev]'
export TORCH_HOME="$PWD/cache/torch"
```

The Blackwell experiments used [CUDA 12.8 and PyTorch 2.8](../requirements-cu128.lock). For this setup, start in a fresh checkout and run the modules directly. The editable installation above would pull in PyTorch 2.6.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-cu128.lock
python -m pip check
export PYTHONPATH="$PWD/src:$PWD"
export TORCH_HOME="$PWD/cache/torch"
export PET_LOCAL_ADDR=127.0.0.1  # single host
```

Use these variables for a GBACHD run on four available GPUs, then follow [the stage commands](#-train-t1-and-t3). The 2→3 example illustrates continuation only. Fix the training budget before starting. Omitting `--stop-after-epoch` runs the full configured T3 schedule. These jobs can be expensive, including their smoke runs. Prefer a compatible delivered parent when one is available.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
launch=(torchrun --standalone --nproc_per_node=4 --module -- kesar)
device=cuda:0
task=data/prepared/v2/gbachd
profile=configs/inference/gbachd.json
smoke=configs/gbachd-smoke.json
formal=configs/gbachd.json
work=runs/gbachd
```

Batch sizes are global across ranks. Keep the process count, device type and effective recipe fixed through each chain of checks. MTH uses a deployment short side of 768 and GBACHD uses 960. Teacher scale has its own setting.

The [GBACHD long-tail variant](../configs/gbachd-longtail.json) uses 70k T3 region negatives, a 45-epoch T4 budget and training-time logit adjustment of 0.18. Pair it with [its smoke configuration](../configs/gbachd-longtail-smoke.json). Inference uses the original logits. Keep the same parents and budgets when isolating the effect of training-time logit adjustment.

### 🔁 Reproduce the joint benchmarks

To reproduce the [three-round validation table](RESULTS.md), use the BF16 configuration and two GPUs. Keep the MTH defaults and apply the GBACHD edit below. Run the count-mismatch and local variants on the same parent for each dataset.

Use a Git checkout with the [CUDA environment](#-gpu-environment-and-budgets) and the prepared task above. For inference only, use the [model bundles](MODELS.md). The joint training command needs a **completed B2 training directory** with the original T3 manifest, T3 and T4 checkpoints and a successful independent evaluation in `delivery/`. The portable weights contain only the inference pair.

Generate the three-round FP32 presets for both datasets, including smoke configurations, and verify them against the checksums in this checkout.

```bash
configs=runs/joint-configs
checksums="$PWD/configs/joint/SHA256SUMS"
python -m tools.prepare_joint_configs --output "$configs"
(cd "$configs" && sha256sum -c "$checksums")
```

For BF16 updates on a supported GPU, generate the configurations below in a fresh directory. The checksums above apply to FP32. Teacher predictions and evaluation use FP32 in both cases.

```bash
configs=runs/joint-bf16
python -m tools.prepare_joint_configs --precision bf16 --output "$configs"
```

| Task | Example starting B2 | Validation | T5 / T6 updates per round |
| --- | --- | --- | ---: |
| `mth` | T1–T4 epochs 93/18/20/25, student, rectangular SKE, predicted lines, anchors first | 153 pages, short side 768 | 690 / 15,600 |
| `gbachd` | T1–T4 epochs 84/22/28/45, EMA, rectified SKE, 70k negatives, annotated lines, anchors first, logit adjustment 0.18 | 100 pages, short side 960 | 450 / 15,500 |

Both presets use seed 20241020, connected components and a 960-pixel segmentation teacher. Per round, T5 uses 10 epochs of 768-pixel patches, four source and 20 target pages per global batch and peak learning rate 0.0001. T6 uses 25 epochs, global batch 1,024 and peak learning rate 0.001. Over three rounds this gives 2,070 / 46,800 updates on MTH and 1,350 / 46,500 on GBACHD. The [generator](../tools/prepare_joint_configs.py) adjusts the MTH template's matching objective and T5 rate.

For the **two-GPU local OSR comparison**, use the BF16 files above. MTH keeps the default budget. The following edit shortens both GBACHD runs to three T5 epochs per round, with three OSR refreshes, 135 segmentation updates and a three-epoch cosine schedule. The smoke files and the 25 T6 epochs stay unchanged. Skip this edit for the three-way SKE, full-line and count-mismatch comparison below, which uses ten T5 epochs in all three runs.

```bash
python - "$configs" <<'PY'
import json
import sys
from pathlib import Path

for scope in ("count", "local"):
    path = Path(sys.argv[1]) / f"gbachd-{scope}.json"
    config = json.loads(path.read_text())
    assert config["precision"] == "bf16"
    config["joint_segmentation"]["epochs"] = 3
    path.write_text(json.dumps(config, indent=2) + "\n")
PY
```

For a new parent, use the [staged workflow](#-train-t1-and-t3) with the generated training and smoke configurations and `configs/inference/$name.json`. Fix the T3 ceiling before training. The mini example's three-epoch ceiling applies to the toy corpus. The initial models in the comparison came from earlier validation-selected checkpoints. New parents can yield different scores.

To train **only count-mismatch OSR**, select a task and set the path to its delivered B2. Use a fresh output directory. Monitor free memory during smoke and keep the same GPU count for smoke, training and replay.

| Setup | T5 pages per GPU (source + target) | T6 characters per GPU |
| --- | ---: | ---: |
| 4 GPUs | 1 + 5 | 256 |
| 2 GPUs | 2 + 10 | 512 |

The launcher starts one process per device. The example uses two GPUs for the paired local OSR comparison. For four GPUs, set the device list to `0,1,2,3`. Keep global batches and learning rates unchanged.

```bash
set -euo pipefail
name=mth                         # or gbachd
parent_run="runs/$name/b2"       # replace with your delivered B2
export CUDA_VISIBLE_DEVICES=0,1
IFS=, read -r -a devices <<< "$CUDA_VISIBLE_DEVICES"
launch=(torchrun --standalone --nproc_per_node="${#devices[@]}" --module -- kesar)
echo "Reading joint configurations from ${configs:?Generate the configurations first}"
work="runs/$name-joint"
joint=(--device cuda:0 --task "data/prepared/v2/$name" --recognition-run "$parent_run")

run_joint_arm() {
  local recipe="$1" config="$2" run="$work/$3"
  "${launch[@]}" joint smoke "${joint[@]}" --recipe "$recipe" \
    --config "$configs/$config-smoke.json" --output "$run-smoke"
  "${launch[@]}" joint evaluate --device cuda:0 --run "$run-smoke" --output "$run-smoke/delivery"
  "${launch[@]}" joint train "${joint[@]}" --recipe "$recipe" \
    --config "$configs/$config.json" --verified-smoke "$run-smoke/verification.json" --output "$run"
  "${launch[@]}" joint evaluate --device cuda:0 --run "$run" --output "$run/delivery"
}

run_joint_arm B3 "$name-count" count
python -m tools.analysis.compare_rounds --run "$work/count" --output "$work/rounds.json"
python -m kesar ocr export --run "$work/count" --output "$work/count-model"
```

To compare LCS-guided local OSR with the count-mismatch run above, use the generated `-local.json` and `-local-smoke.json` files.

```bash
run_joint_arm B3 "$name-local" local
python -m tools.analysis.compare_rounds --run "$work/local" --output "$work/local-rounds.json"
python -m kesar ocr export --run "$work/local" --output "$work/local-model"
python -m tools.analysis.compare_rounds --run "$work/local" --count-control "$work/count" \
  --output "$work/local-vs-count.json"
```

The paired report compares each T5 and T6 endpoint in both runs. Its primary result is **local minus count-mismatch page CER at the last T6**. A negative difference favors local OSR. Both runs must share the same source, parent, settings apart from `osr_scope`, and update counts. The `shared_lines` diagnostic is restricted to reference lines matched by both final segmenters. It excludes missed and extra lines, which still contribute to page CER.

For the **GBACHD two-way comparison**, use the same configuration for B2 and the count-mismatch run. B2 ignores `osr_scope`.

```bash
run_joint_arm B2 "$name-count" ske-control
python -m tools.analysis.compare_joint --control "$work/ske-control" --osr "$work/count" \
  --output "$work/count-vs-ske.json"
```

For a **three-way comparison**, choose this block in place of the two-way block. It adds two full training runs, one for SKE refresh and one for full-line OSR. The same B2 control serves both OSR scopes. Use a common checkout, parent, dataset, decoder and device setup for all three runs.

```bash
run_joint_arm B2 "$name" ske
run_joint_arm B3 "$name" full
python -m tools.analysis.compare_joint --control "$work/ske" --osr "$work/full" \
  --count-mismatch "$work/count" --output "$work/comparison.json"
```

Read [the contrast definitions](#-compare-full-line-and-count-mismatch-osr) before interpreting the report. The comparison command requires the same training source, process count and frozen predictions for all three runs. Keep test pages out of model development.

## 🧰 Research and maintenance commands

Run `kesar COMMAND --help` in an editable checkout for the arguments to each command. See [Architecture](ARCHITECTURE.md) for the corresponding modules.

| Purpose | Commands |
| --- | --- |
| Run complete T1–T6 studies | `ocr smoke`, `ocr train` and `study-ocr` |
| Run staged two-dataset queues | `study-segmentation` and `study-recognition` |
| Compare frozen segmentation, scales and decoding | `diagnose-scale`, `evaluate-decoder`, `probe-decoder` and `audit-errors` |
| Inspect recognition and validation-only selection | `audit-recognition` and `select-recognition` |
| Measure throughput or summarize an existing run | `benchmark` and `summarize` |
| Observe a Linux study with read-only access to `/proc` | `watch` |

In the six-stage workflow, B0 uses raw segmentation and direct recognition. B1 enables SKE. B2 adds ABM. B3 adds OSR at T5. The staged `joint` command starts at T5 with a delivered B2 and inherits its decoder.

For training directly from T1, `ocr smoke` and `ocr train` accept the same `--profile` for the teacher scale and deployment decoder. Use `--profile data/mini/profile.json` for the 96-pixel example. The default settings target full-size pages. Both workflows repeat T5 and T6 according to `joint_rounds`.

Use `kesar summarize --run RUN --output summary.json` on a completed `ocr` or `joint` training directory. It reports per-block update counts and the pseudo-label coverage at the delivered epochs. Use [the paired round comparison](#-joint-optimization) for validation changes after independent replay.

For a monitored study, set `target.json` in a separate directory with an absolute `study` path, `workflow` set to `segmentation` or `recognition` and `recipe` set to `B1` or, for recognition only, `B2`. Use `kesar watch --directory monitor --check` for one JSON health report. Omit `--check` for polling. The monitor rechecks suspected failures after a short grace period and exits with status 1 if failure or stalling persists. Completion or a `STOP` file in the monitor directory ends polling. The monitor only reports status on stdout.
