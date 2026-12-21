# 🧠 How KESAR learns from lines

A line transcript gives the characters in order. Where does one character end and the next begin? KESAR uses the structure of Chinese characters to propose boundaries, then lets the segmenter and recognizer improve each other's training labels.

The [three examples](../README.md#-how-it-works) illustrate corrections during training. In the ABM and OSR panels, read each column from top to bottom. The right column shows the input and the left shows the correction.

## 📚 Supervision

The source collection has line annotations and character boxes. The target collection supplies **line polygons and transcriptions** during training. Target character boxes play no part in training, pseudo-label filtering or model selection. At inference KESAR reads a page image alone.

The [AAAI 2024 paper](https://ojs.aaai.org/index.php/AAAI/article/view/28683) describes the method. This guide explains the [PyTorch implementation](../src/kesar), including the choices that differ from [the original code](https://github.com/AbductiveLearning/ABL-HD).

## 📐 Structural knowledge

Structure knowledge enhancement (SKE) uses the typical height of a character in a line to correct segmentation proposals. For example, two side-by-side components may belong to a single character such as 明. A tall component may contain two touching characters.

The [GBACHD pipeline](../src/kesar/inference/submitted_structure.py) rectifies the line image and response map together. It applies [structural rules](../src/kesar/reasoning/submitted_structure.py) and checks for ink in the image. It then [maps the boxes back](../src/kesar/training/rectified_pseudo.py) as quadrilaterals, preserving the line's tilt. The MTH recipe uses rectangular boxes and the segmenter's response map.

## 🔤 Abductive matching

The recognizer reads the second character as **商**. The characters above and below it, 山 and 水, match the transcript. Exactly one crop falls between these anchors, and the transcript places **高** there. Abductive matching (ABM) assigns that label to the crop. This can teach the recognizer characters it has never seen in the source collection.

[ABM](../src/kesar/reasoning/matching.py) propagates labels when the distance between anchors agrees in both sequences and is at most four positions. A virtual start lets it label the beginning of a line. The closing anchor must be a real match. The benchmark recipes prioritize exact matches, then maximize coverage.

## 🧩 Oversegmentation and recombination

In the example, a single tall box contains **高** above **水**. Oversegmentation and recombination (OSR) bisects each candidate box along the reading direction, producing upper and lower halves for vertical text. The recognizer scores groups of one to four consecutive fragments against the transcript. A [dynamic program](../src/kesar/reasoning/recombination.py) finds the partition with the highest sum of target character probabilities. It covers every fragment in the search region exactly once.

The [training configuration](USAGE.md#-reproduce-the-joint-benchmarks) controls where to search.

| Scope | Region to reconsider |
| --- | --- |
| Full line | Every eligible line. |
| Count mismatch | The whole line if the box count differs from the transcript length. |
| Local | Short gaps with unequal counts between exact matches in a longest common subsequence (LCS), including gaps at the ends. |

A missing boundary and an extra cut can cancel in the total count. [Local OSR](../src/kesar/reasoning/local_osr.py) can still repair both gaps. If a gap alone has no valid partition, the search can include adjacent anchors, up to six transcript characters in total. Unresolved gaps keep their original boxes.

Local OSR borrows the original implementation's LCS anchors. In each window this version uses exact partition search with full-vocabulary probabilities. The original used beam search and additional geometric scores.

## 🔁 Joint optimization

Each [round](../src/kesar/training/joint_stages.py) starts with a segmenter and a recognizer. The first pair comes from T3 and T4.

1. **Update the segmenter (T5).** Freeze the recognizer. Before each epoch, the current segmenter proposes fresh boxes. B2 keeps eligible SKE proposals. B3 uses the recognizer to score OSR alternatives. Train for one epoch on the refreshed targets.
2. **Update the recognizer (T6).** Freeze the updated segmenter and extract character crops. Before each epoch, the current recognizer predicts labels and ABM aligns them with the transcripts. Train for one epoch on the refreshed labels.

The updated pair starts the next round. The training configuration sets the number of rounds through `joint_rounds`. See the [evaluation protocol](RESULTS.md#-evaluation-protocol) for the schedule used in our experiments.

<details>
<summary>Implementation details</summary>

- **Proposals.** During rectified T3 training, count confidence is $c = \max(0, 1 - |N - M| / N)$ for $N$ transcript characters and $M$ proposals. At $c \le 0.5$, equally spaced proposals undergo ink filtering at weight 0.5. [T5](../src/kesar/training/joint_pseudo.py) uses the original proposals and requires $N \le 2M \le 4N$. Both arms weight eligible rectified lines by $\max(0.5,c)$ and rectangular lines by 1.
- **Networks.** The segmenter combines a ResNet50 encoder, a U-Net++ decoder and a two-channel CRAFT head. The ResNet34 recognizer takes 96 × 96 grayscale crops. The discrete reasoning steps run outside backpropagation.
- **Optimization.** Each block restarts its optimizer and learning rate schedule. The student supplies online proposals. When enabled, parameter averaging applies to evaluation weights. The [benchmark guide](USAGE.md#-gpu-environment-and-budgets) lists the recipes and optional long-tail adjustment.

</details>
