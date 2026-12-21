# 📚 Data and third-party software

## 📂 Benchmark inputs

The release supplies split lists, duplicate checks and aggregate metrics. Obtain images and annotations directly from the providers under their terms. For your own corpus, see [custom preparation](USAGE.md#-use-your-own-pages). The [synthetic tutorial](USAGE.md#-train-on-a-small-corpus) works without these downloads.

| Source | Archive | Contents used here |
| --- | --- | --- |
| [TKH and MTH](https://drive.google.com/file/d/1JOFWYmiM2Ljcn1qJII2yHSGNA_0eouaj/view) | `TKHMTH2200.zip` | 999 TKH pages and the 1,000 + 1,200 MTH pages, with text annotations |
| [GBACHD](https://iacc.pazhoulab-huangpu.com/dataset/41.html) | `dataset.zip` | 1,000 labeled pages for training and validation |
| [GBACHD](https://iacc.pazhoulab-huangpu.com/dataset/41.html) | `dataset-2.zip` | 1,000 test images without public labels |

The following SHA-256 values identify the archives used in these experiments. A repackaged download may have different bytes. Check its directory layout and page membership before comparing results.

```text
6af2b2f03005bd7507faca49c94795ab724cb894e0dbdf3376ebb52084eac0ec  TKHMTH2200.zip
b46bf3a11a4975b5928df8d64acd3271b0833ae5e22497ff2acc9d0898ada1d4  dataset.zip
a841d5303ba1879cab1a688fcd28a23e63298e88573a93cb0323c2d2ad1ada80  dataset-2.zip
```

Follow [benchmark preparation](USAGE.md#-benchmark-data-and-gpus) to generate the manifests. TKH provides character boxes. The two target domains use line polygons and text during training. Target character boxes are excluded from supervision, filtering and selection. The vocabulary comes from training labels.

## 🔎 Splits and overlap

| Task | TKH training pages | Target training pages | Target validation pages | Target validation characters |
| --- | ---: | ---: | ---: | ---: |
| TKH → MTH | 540 | 1,379 | 153 | 54,732 |
| TKH → GBACHD | 533 | 900 | 100 | 48,881 |

The [split lists](../resources/splits/README.md) preserve the historical TKH and MTH test membership. Training preparation excludes duplicates of test pages and accounts for [six manually checked near-duplicate pairs](../resources/verified_duplicates.json). These checks do not establish book-level independence.

Keep the tasks separate. Sixteen MTH test pages also appear in GBACHD training. Reusing GBACHD-trained weights to score that MTH test set would contaminate the comparison. The GBACHD split used by the original paper differs from the publicly labeled data available here. The [current results](RESULTS.md) use validation pages.

## 📜 Software and model provenance

The [original KESAR implementation](https://github.com/AbductiveLearning/ABL-HD) accompanies the [paper](https://doi.org/10.1609/aaai.v38i8.28683). This package implements the reasoning procedures in Python and NumPy. The [method notes](METHOD.md) describe the changes.

The segmenter uses a U-Net++ with a ResNet50 encoder from [Segmentation Models PyTorch](https://github.com/qubvel-org/segmentation_models.pytorch) and a [CRAFT](https://arxiv.org/abs/1904.01941)-style region and affinity head. The recognizer uses a single-channel ResNet34 from [TorchVision](https://github.com/pytorch/vision). Benchmark training initializes from ImageNet weights. Prediction from a released bundle needs no separate backbone download. The [package manifest](../pyproject.toml) lists runtime dependencies.

The [MIT License](../LICENSE) covers the KESAR code, documentation, synthetic examples and released inference weights. Third-party software, original pretrained backbones and benchmark datasets retain their respective terms. No benchmark images, transcriptions or standalone pretrained backbones are included.
