<h1 align="center">
  <img src="docs/assets/kesar.png" width="100%" alt="KESAR — Historical Chinese OCR. Four boxes mark the characters 山高水長 in a vertical column.">
</h1>

<p align="center">
  <strong>Knowledge-Enhanced Historical Document Segmentation and Recognition</strong><br>
  En-Hao Gao, Yu-Xuan Huang, Wen-Chao Hu, Xin-Hao Zhu, Wang-Zhou Dai<br>
  Nanjing University
</p>

<p align="center">
  <a href="https://doi.org/10.1609/aaai.v38i8.28683"><img src="https://img.shields.io/badge/Paper-AAAI_2024-b7402d" alt="AAAI 2024 paper"></a>
  <a href="docs/MODELS.md"><img src="https://img.shields.io/badge/Models-Download-276459" alt="Download models"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-425b76" alt="MIT license"></a>
</p>

**KESAR** uses abductive learning to read historical Chinese documents. After learning from a collection with character boxes, it adapts to new pages using only **line polygons and transcriptions**.

## 🧠 How it works

![SKE joins the two parts of 明. In the vertical examples, the right column shows the input and the left shows the correction. ABM replaces 商 with 高. OSR splits one tall box into separate boxes for 高 and 水.](docs/assets/method.png)

1. **[Structural knowledge (SKE)](docs/METHOD.md#-structural-knowledge)** helps the segmenter join detached radicals and split touching characters.
2. **[Abductive matching (ABM)](docs/METHOD.md#-abductive-matching)** uses recognized characters as anchors. Here, the matches 山 above and 水 below help identify the character between them as 高.
3. **[Oversegmentation and recombination (OSR)](docs/METHOD.md#-oversegmentation-and-recombination)** lets the recognizer score alternative boundaries and send revised boxes back to the segmenter.

In each round of [joint optimization](docs/METHOD.md#-joint-optimization), the segmenter learns from the revised boxes. The recognizer then learns from character crops produced by the updated segmenter.

[PyTorch training guide](docs/USAGE.md#-reproduce-the-joint-benchmarks) · [Original implementation](https://github.com/AbductiveLearning/ABL-HD)

## 🚀 Quick start

From the repository root on Linux, try the three reasoning steps on CPU with Python 3.11 or 3.12. The example needs no datasets or weights.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install \
  torch==2.6.0 torchvision==0.21.0 \
  -i https://download.pytorch.org/whl/cpu
python -m pip install -e '.[dev]'
python examples/reasoning.py
```

To read an upright page, [download and unpack a model](docs/MODELS.md). Pass its directory to `--bundle`.

```bash
kesar ocr predict --device cpu \
  --bundle artifacts/model \
  --images page.png --output page.jsonl
```

Each line in the prediction includes its polygon, text, character boxes and probabilities.

[Train a small example](docs/USAGE.md#-train-on-a-small-corpus) · [Use your own pages](docs/USAGE.md#-use-your-own-pages) · [Benchmark data](docs/DATA.md) · [All guides](docs/README.md)

## 📊 Results

In our [AAAI 2024 study](https://ojs.aaai.org/index.php/AAAI/article/view/28683), KESAR learned from character boxes on TKH and adapted to MTH and GBACHD using only line annotations. The first two tables show test scores from that study.

### 📐 Text line segmentation

| Method | MTH F1 ↑ | GBACHD F1 ↑ |
| --- | ---: | ---: |
| PSENet | 87.8% | 77.5% |
| FCENet | 80.2% | 70.0% |
| CRAFT | 89.5% | 87.5% |
| KESAR without joint optimization | 93.1% | 93.5% |
| **KESAR** | **93.2%** | **94.2%** |

Adding structural knowledge to CRAFT improved line F1 by **3.6 points on MTH** and **6.0 points on GBACHD**. Joint optimization added another 0.1 and 0.7 points, respectively.

### 🔤 Text recognition (1−NED)

| Method | MTH ↑ | GBACHD ↑ |
| --- | ---: | ---: |
| RobustScanner | 0.905 | 0.722 |
| ABINet | 0.900 | 0.718 |
| **KESAR** | **0.924** | **0.875** |

KESAR improved 1−NED (one minus normalized edit distance) over RobustScanner by **0.019 on MTH** and **0.153 on GBACHD**. The successful abduction rate during training reached 99.6% and 99.2%, respectively (Table 3 in the paper).

### 🔁 Joint optimization

We compared [two OSR variants](docs/MODELS.md) on the MTH and GBACHD validation sets. Full-page character error rate (CER) counts edits on matched lines and every character on missed or extra lines.

| Training | MTH CER ↓ | GBACHD CER ↓ |
| --- | ---: | ---: |
| Before joint optimization | 8.37% | 15.94% |
| Count-mismatch OSR | 6.75% | 15.73% |
| LCS-guided local OSR | 6.76% | 15.55% |

With local OSR, KESAR made **882 fewer edits on MTH** and **193 fewer on GBACHD** than the starting models. See the [evaluation protocol and paired confidence intervals](docs/RESULTS.md) for the comparison between OSR variants.

## 📖 Citation

If you use KESAR, please cite our paper. [Download BibTeX](CITATION.bib)

```bibtex
@article{Gao2024KESAR,
  author = {En-Hao Gao and Yu-Xuan Huang and Wen-Chao Hu and Xin-Hao Zhu and Wang-Zhou Dai},
  title = {Knowledge-Enhanced Historical Document Segmentation and Recognition},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume = {38},
  number = {8},
  pages = {8409--8416},
  year = {2024},
  doi = {10.1609/aaai.v38i8.28683},
  url = {https://ojs.aaai.org/index.php/AAAI/article/view/28683}
}
```
