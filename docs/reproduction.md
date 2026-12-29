# Reproduction record

We compared inference using the exported SafeTensors files with the original experiment implementations and the revised manuscript tables. [reference.json](../results/reference.json) records the original checkpoint hashes, epochs, active parameter counts, printed percentages and the two sets of measured pixel counts. [SHA256SUMS](../weights/SHA256SUMS) identifies the exported files.

## Environments

| Reference | Python | PyTorch | CUDA / cuDNN | NumPy | Pillow | SafeTensors |
|---|---|---|---|---|---|---|
| `torch110` (default) | 3.8.16 | 1.10.0+cu113 | 11.3 / 8.2.0 | 1.24.4 | 9.4.0 | 0.5.0 |
| `torch291` | 3.11.14 | 2.9.1+cu128 | 12.8 / 9.10.2 | 2.4.1 | 12.1.0 | 0.7.0 |

Both evaluations used an NVIDIA RTX A6000, full-precision model tensors, default backend flags, evaluation mode and no test-time augmentation. The [pinned requirements](../requirements-reference.txt) target the legacy stack on Linux x86-64. Install the general [requirements](../requirements.txt) with a suitable PyTorch build for other systems. The archives contain the code and checkpoints only. Dependency installation can require network access or a local package cache.

The model produces two channels of logits. The final resize uses bilinear interpolation with `align_corners=True`. The class with the larger logit wins and ties go to unchanged. All images contribute to the confusion matrix, including a partial final batch. Precision is TP/(TP+FP), recall is TP/(TP+FN), F1 is 2TP/(2TP+FP+FN), and change IoU is TP/(TP+FP+FN). A zero denominator gives zero. Scores in JSON are fractions except for fields marked as percentages or percentage points.

## Comparison modes

Use [data verification](data.md) first to check the decoded pixels. Then run from the repository root, for example

```bash
python evaluate.py --profile xiongan --data-root data/xiongan --exact-counts --require-paper
python evaluate.py --profile htcd --data-root data/htcd --exact-counts --require-paper
python evaluate.py --profile components --data-root data/xiongan --exact-counts
python evaluate.py --profile frequency --data-root data/xiongan --exact-counts
```

- `--verify` checks checkpoint hash, test names, dimensions, number of pairs and the four metrics rounded to two decimal percent against the selected measured reference. `paper_differences_pp` separately lists measured minus printed percentages for metrics in the paper.
- `--exact-counts` also requires the four integer totals to match. `--require-paper` also requires zero differences against the printed accuracy fields. Both imply `--verify` and may be combined.
- `--reference torch291` selects the second recorded run for comparison. This flag changes only the comparison target. It cannot change model predictions or the paper values.
- `--output-dir PATH --save-masks` writes `PATH/<profile>/{metrics.json,per_tile.csv,masks/}`. Use a fresh destination. Omitting `--verify` permits different split names within the folders and user-trained checkpoints. For CPUs or other GPU stacks, inspect the measured counts even if exact equality fails.

## Main results and component ablations

Full test splits, batch size 1, percentages on `torch110`.

| Table | Profile | Precision | Recall | F1 | IoU |
|---|---|---:|---:|---:|---:|
| 1, 3 | `xiongan` | 81.31 | 85.28 | 83.25 | 71.30 |
| 2 | `htcd` | 93.13 | 97.22 | 95.13 | 90.72 |
| 3 | `baseline` | 72.89 | 89.66 | 80.41 | 67.24 |
| 3 | `style-only` | 78.71 | 85.51 | 81.97 | 69.44 |
| 3 | `interaction-only` | 77.44 | 86.65 | **81.79** | 69.19 |

For the two main checkpoints, all 413 XiongAn masks and 1,321 HTCD masks matched the original implementations pixel for pixel with the same batch size. All three component variants also matched the corresponding archived masks on all 413 images. The exported models use only the active inference layers. See [training.md](training.md) for the architectural differences and [data.md](data.md#split-audit) for the limits of the split.

| Profile | TN | FP | FN | TP |
|---|---:|---:|---:|---:|
| `xiongan` | 104,236,677 | 660,299 | 495,909 | 2,872,587 |
| `htcd` | 84,541,284 | 135,978 | 52,661 | 1,843,133 |
| `interaction-only` | 104,046,603 | 850,373 | 449,539 | 2,918,957 |

**Known differences**

1. Table 3 prints 81.78 for the interaction-only F1. The counts above give 81.788404%, which rounds to 81.79%. The original and released masks agree. The discrepancy is retained in the comparison output. `--require-paper` fails on this profile.
2. HTCD IoU is 90.715543% in the reference stack and 90.714515% on `torch291`. A change of about 0.00103 percentage points crosses the two-decimal rounding boundary. The newer run displays 90.71% and fails the strict paper check. The other main fields still match at two decimals. Device, batch size and backend kernels can affect predictions near the decision boundary.

## Frequency ablations and fold statistics

Table 4 uses the controlled XiongAn checkpoints at batch size 4. The 8 × 413 per-image confusion matrices agree with the original experiment records. Each row uses a separately trained model. The paired difference is relative to `freq-low`, in percentage points. Intervals below retain two decimals.

| Profile | IoU (%) | ΔIoU | Paired 95% interval |
|---|---:|---:|---:|
| `freq-low` | 69.75 | 0.00 | — |
| `freq-high` | 65.06 | −4.69 | [−5.88, −3.54] |
| `freq-mid` | 65.96 | −3.79 | [−4.94, −2.63] |
| `freq-full` | 69.32 | −0.43 | [−1.22, +0.37] |
| `freq-r010` | 68.80 | −0.95 | [−1.76, −0.18] |
| `freq-r040` | 69.55 | −0.20 | [−0.91, +0.52] |
| `freq-circle` | 69.43 | −0.32 | [−1.08, +0.45] |
| `freq-gaussian` | 68.84 | −0.91 | [−1.75, −0.04] |

`python analyze.py` reads the archived counts. To analyze a fresh `--profile frequency --output-dir outputs` run, use `python analyze.py --input-dir outputs`. The script uses the original evaluation order, a seeded NumPy generator, 2,000 image-level bootstrap draws per interval and matched samples for each paired difference. It also evaluates the same fixed `freq-low` model on five disjoint subsets of the 413 test tiles over 200 partitions. The seed-zero fold means and sample standard deviations are 69.36 ± 3.22% IoU and 81.87 ± 2.28% F1. See [analysis.json](../results/analysis.json). This procedure measures variation over evaluation tiles. Overlapping tiles may be correlated, and no fold is retrained.

## Efficiency

`benchmark.py` times the XiongAn forward pass through the decoder before the final full-resolution interpolation. It excludes file I/O, preprocessing and mask export. It uses synthetic 512 × 512 pairs, batch size 1, FP32 tensors, cuDNN benchmarking and CUDA events. The default discards 50 warmups and takes the upper median of 500 synchronized timings.

```bash
python benchmark.py
# Optional MAC counts using the original THOP version
python -m pip install thop==0.1.1.post2209072238
python benchmark.py --profile xiongan --macs --counts-only
python benchmark.py --profile baseline --macs --counts-only
```

THOP counts 22,950,546 active parameters and 37,948,236,032 MACs for `xiongan` and `interaction-only`. It counts 22,891,394 parameters and 36,564,107,264 MACs for `baseline` and `style-only`. THOP omits unhandled operations such as complex FFTs. The four rounded values match Tables 1 and 3.

Table 1 reports 90.6 FPS. Three new RTX A6000 runs of the release on `torch110` yielded 83.4, 86.6 and 90.2 FPS. The earlier benchmark implementation measured 85.3 FPS in a separate run on this system. Throughput is sensitive to the host, GPU load, clocks and kernels.
