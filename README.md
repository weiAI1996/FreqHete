# FreqHete

**Heterogeneous change detection via frequency domain interaction and statistical style embedding**<br>
Wei Jing, Qiang Li and Qi Wang · *Pattern Recognition* 180 (2026), 114393<br>
[Paper](https://doi.org/10.1016/j.patcog.2026.114393) · [中文说明](README.zh-CN.md) · [Weights](weights/README.md) · [Data](docs/data.md) · [Reproduction](docs/reproduction.md) · [Training](docs/training.md)

FreqHete predicts a binary change mask from two co-registered observations of the same area. The repository includes training and inference scripts, full-split evaluation and per-tile results for the ablations in Tables 3 and 4. The two main checkpoints use different model variants. Choose the profile for the sensor pair.

| Profile | A → B | Test pairs | Precision | Recall | F1 | Change IoU | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---|
| `xiongan` | Optical → SAR | 413 | 81.31 | 85.28 | 83.25 | 71.30 | [Download XiongAn weights](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-xiongan.safetensors) |
| `htcd` | Satellite → UAV | 1,321 | 93.13 | 97.22 | 95.13 | 90.72 | [Download HTCD weights](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-htcd.safetensors) |

Percentages come from full test-set inference with the released weights in the [reference environment](requirements-reference.txt). Both rows agree with Tables 1 and 2 at the reported precision. The [verification notes](docs/reproduction.md) cover a one-hundredth-point F1 discrepancy in Table 3 and a rounding difference on newer PyTorch.

**Split caveat.** The archived validation and test sets coincide for each dataset. Every HTCD test tile also shares pixels with the training set because of overlapping crops. These scores describe the archived splits. See the [overlap audit](docs/data.md#split-audit) before interpreting generalization.

## Quick start

Run commands from the project root. Use a Python environment with a PyTorch build appropriate for your hardware. For a fresh environment, the general dependencies can be installed with

```bash
python -m pip install -r requirements.txt
```

For the original evaluation stack use Python 3.8 and `requirements-reference.txt` in a separate environment. Download the checkpoint for your profile from the table and save it in `weights/` with its original filename. The public release provides the two main checkpoints. Inference on your own image pairs uses the checkpoint and the paired images. [Release v1.0.0](https://github.com/weiAI1996/FreqHete/releases/tag/v1.0.0)

```bash
# Verify the checkpoint files you downloaded
(cd weights && sha256sum -c --ignore-missing SHA256SUMS)

# One co-registered pair of 8-bit, three-channel PNG images
python predict.py --profile xiongan --a optical.png --b sar.png --output change.png

# Matching names in two directories, without labels
python predict.py --profile htcd --a satellite --b uav --output predictions
```

The output is an 8-bit PNG at the input resolution, with 0 for unchanged pixels and 255 for change. Use fresh output paths. Add `--device cpu` to run without CUDA. For large scenes use registered tiles at the training scale, 512 × 512 for XiongAn and 256 × 256 for HTCD.

## Reproduce the paper

| Dataset | Original dataset download | Extraction code |
|---|---|---|
| XiongAn | [Baidu Netdisk](https://pan.baidu.com/s/1S3nu7Hf8DV1Leu_JVkarig) | `open` |
| HTCD | [Baidu Netdisk](https://pan.baidu.com/s/1cwlbQo5fAmlKkU1eMcGHww) | `n854` |

Arrange [paired tiles and binary masks](docs/data.md) under `data/xiongan/test/{A,B,label}` and `data/htcd/test/{A,B,label}`, or supply your own roots. Use identical filenames for each triple.

```bash
python prepare_data.py --dataset xiongan --data-root data/xiongan --split test
python prepare_data.py --dataset htcd --data-root data/htcd --split test

python evaluate.py --profile xiongan --data-root data/xiongan --require-paper --output-dir outputs
python evaluate.py --profile htcd --data-root data/htcd --require-paper --output-dir outputs
```

`--require-paper` checks the released checkpoint, test manifest, input sizes, measured reference percentages and printed paper metrics. For a different software stack, see [comparison modes](docs/reproduction.md#comparison-modes). Evaluation writes `metrics.json` and `per_tile.csv` to each profile directory. Add `--save-masks` to export binary predictions.

The commands below require the corresponding archived ablation checkpoints.

```bash
# Table 3 includes the XiongAn main model. Use a new output location.
python evaluate.py --profile components --data-root data/xiongan --verify --output-dir ablations
python evaluate.py --profile frequency --data-root data/xiongan --verify --output-dir ablations
python analyze.py --input-dir ablations
```

With no dataset or checkpoint files, `python analyze.py` reproduces the paired bootstrap and five-fold evaluation from the bundled [per-tile confusion counts](results/). Run `python -m unittest discover -s tests -v` for CPU tests. See [training instructions](docs/training.md) for the archived configurations and the differences from the manuscript.

## Citation

```bibtex
@article{jing2026freqhete,
  title   = {Heterogeneous change detection via frequency domain interaction and statistical style embedding},
  author  = {Jing, Wei and Li, Qiang and Wang, Qi},
  journal = {Pattern Recognition},
  volume  = {180},
  pages   = {114393},
  year    = {2026},
  doi     = {10.1016/j.patcog.2026.114393}
}
```

## License

The [MIT License](LICENSE) covers the FreqHete authors' code and the model weights listed in [SHA256SUMS](weights/SHA256SUMS). Datasets, paper content, third-party packages and third-party pretrained backbones remain subject to their own terms.
