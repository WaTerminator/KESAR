# 📊 Validation results

These scores are for the [pretrained models](MODELS.md). The [original experiments](../README.md#-results) used a different evaluation protocol and a different GBACHD split.

## 📑 Final models

Both variants started from the same predictions on each dataset. Before joint training, the models made 4,581 edits over 54,732 reference characters on MTH and 7,794 over 48,881 on GBACHD.

| Dataset | OSR scope | Line F1 ↑ | 1−NED ↑ | Page CER ↓ |
| --- | --- | ---: | ---: | ---: |
| MTH | Count mismatch | 94.67% | 92.34% | 6.75% |
| MTH | Local | 94.55% | 92.57% | 6.76% |
| GBACHD | Count mismatch | 94.30% | 86.12% | 15.73% |
| GBACHD | Local | 94.34% | 86.08% | 15.55% |

[Count-mismatch OSR](METHOD.md#-oversegmentation-and-recombination) revisits a whole line when its box count differs from the transcript length. Local OSR uses longest common subsequence matches to restrict the search to short gaps.

Local minus count-mismatch CER was **+0.011** percentage points on MTH and **−0.180** on GBACHD. The paired 95% intervals were [−0.244, +0.240] and [−0.526, +0.172]. Both include zero.

## 📏 Evaluation protocol

- **Data.** The [validation splits](DATA.md#-splits-and-overlap) contain 153 MTH pages and 100 GBACHD pages. Test pages played no part in training or model selection.
- **Training.** Both variants used the same validation-selected starting models and one seed per dataset. We alternated segmentation and recognition for three rounds and kept the last epoch of each block. Each round used 10 segmentation epochs on MTH and 3 on GBACHD, then 25 recognition epochs. Earlier validation results informed the shorter GBACHD schedule.
- **Scoring.** [Line F1 and page CER](../src/kesar/evaluation.py) use one-to-one line matches at IoU ≥ 0.5. CER counts edits on matched lines and all characters on missed and extra lines. [Conditional 1−NED](../src/kesar/diagnostics/recognition_metrics.py) groups character predictions by reference line polygons after inference and averages over all eligible lines, including empty predictions.
- **Uncertainty.** We resampled paired validation pages 10,000 times with seed `20261026`. The intervals describe variation across pages for fixed models.

## 🔁 Reproduction

Each run used two GPUs, A100 for MTH and RTX PRO 6000 for GBACHD. Independent evaluation reproduced predictions and metrics for the starting pair and all six block endpoints. The runs used different code revisions, recorded with source digests in the supplementary comparison files. For a [fresh comparison](USAGE.md#-reproduce-the-joint-benchmarks), train both variants from the same checkout.
