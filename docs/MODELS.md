# 📦 Model weights

KESAR reads upright vertical Chinese text in columns ordered from right to left. Each archive contains a segmenter, a recognizer, a vocabulary, a manifest and the [MIT license](../LICENSE).

## 📥 Downloads

Find published weights on [GitHub Releases](https://github.com/WaTerminator/KESAR/releases). The following filenames identify the final pairs from the [three-round experiments](RESULTS.md). Choose the collection closest to your pages. The two [OSR variants](METHOD.md#-oversegmentation-and-recombination) differ in how they refine boxes during training. Both take only an image at inference.

| Dataset | OSR scope | Archive |
| --- | --- | --- |
| MTH | Local | `kesar-mth-local-r3.tar.gz` |
| MTH | Count mismatch | `kesar-mth-count-r3.tar.gz` |
| GBACHD | Local | `kesar-gbachd-local-r3.tar.gz` |
| GBACHD | Count mismatch | `kesar-gbachd-count-2gpu-r3.tar.gz` |

## 🚀 Read a page

Install KESAR with the [quick start](../README.md#-quick-start). Save one archive in the repository root. Set `model` to the archive name without `.tar.gz`. Use a fresh directory for each model.

```bash
set -euo pipefail
model=kesar-mth-local-r3
grep -F "  $model.tar.gz" docs/weights.sha256 | sha256sum --check --strict -
mkdir -p artifacts
mkdir artifacts/model
tar -xzf "$model.tar.gz" --strip-components=1 -C artifacts/model
```

Place an upright image in the repository root as `page.png` and run inference.

```bash
kesar ocr predict --device cpu \
  --bundle artifacts/model \
  --images page.png --output page.jsonl
```

The output includes line polygons, text, character boxes and probabilities. The companion `page.jsonl.manifest.json` records the model, decoder and input hashes. Use a fresh output name for each prediction. With a supported CUDA installation you can pass `--device cuda:0`.

## 📏 Evaluate a split

Use a [prepared task](USAGE.md#-benchmark-data-and-gpus) that matches the model's collection.

```bash
name=mth
kesar ocr evaluate --device cpu --bundle artifacts/model \
  --manifest "data/prepared/v2/$name/target_val.jsonl" \
  --output "artifacts/$model-val.json"
```

This command reports page scores. [Conditional recognition](RESULTS.md#-evaluation-protocol) uses reference polygons and is computed separately. A portable bundle supports inference and evaluation. Continuing joint training requires a complete B2 training run.

## 🔎 Limitations

Dense columns can merge and small annotations can disappear. Each detected box yields one character, so a missing box can leave a gap in the transcript. Check the original image when quoting text. Keep the [two benchmark tasks separate](DATA.md#-splits-and-overlap) because some pages overlap across collections.
