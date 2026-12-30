# Data preparation

Use the datasets under the terms of their providers. The release supplies split manifests, pixel checksums and per-tile evaluation counts. It excludes scene imagery, tiles and labels.

| Dataset | Source | Original dataset download | A | B | Size / stride | Train / test |
|---|---|---|---|---|---|---:|
| XiongAn | [HeteCD](https://github.com/weiAI1996/HeteCD) · [paper](https://doi.org/10.1016/j.isprsjprs.2025.03.008) | [Baidu Netdisk](https://pan.baidu.com/s/1S3nu7Hf8DV1Leu_JVkarig), code `open` | GF-2 optical RGB | GF-3 SAR, three bands in benchmark order | 512 / 256 px | 1,901 / 413 |
| HTCD | [SUNet](https://github.com/ShaoRuizhe/SUNet-change_detection) · [paper](https://doi.org/10.3390/rs13183750) | [Baidu Netdisk](https://pan.baidu.com/s/1cwlbQo5fAmlKkU1eMcGHww), code `n854` | Satellite RGB | UAV RGB | 256 / 128 px | 3,080 / 1,321 |

Use the co-registered 8-bit benchmark products. New registrations, channel order changes, resampling or different radiometric conversions can change predictions. The supplied scripts start from registered images or tiles and do not perform raw SAR calibration, registration or sensor resampling.

## Existing tiles

Use one root per dataset. A split directory contains three folders with matching filenames. An evaluation-only root needs just the test folder.

```text
data/xiongan/
  train/
    A/
    B/
    label/
  test/
    A/189227_098379_1024_2560.png
    B/189227_098379_1024_2560.png
    label/189227_098379_1024_2560.png
```

- Both images must use PNG RGB mode. The loader divides by 255 and then normalizes each channel with mean 0.5 and standard deviation 0.5. SAR tiles use the three stored channels as supplied.
- Labels are single-channel masks with values 0/1 or 0/255. The change class is positive. There is no ignore value.
- A flat root with `A/`, `B/`, `label/` is also supported. The [manifests](../splits/) select the split. For a custom dataset with different filenames, use split subdirectories and omit `--verify`.
- If the requested split subdirectory exists, it takes precedence. For new training experiments, add a separate `val/` with the same three folders and keep test imagery out of model selection.

Check the exact evaluation inputs by running

```bash
python prepare_data.py --dataset xiongan --split test --data-root data/xiongan
python prepare_data.py --dataset htcd --split test --data-root data/htcd
```

For each filename in sorted order, the checker hashes `A`, `B` and `label` in sequence. Each part contributes the UTF-8 bytes of `<part>/<name>` followed by a newline and the decoded, row-major pixel bytes. Labels are normalized to 0/255 first. The [reference digests](../splits/checksums.json) therefore allow lossless PNG re-encoding. A mismatch exits with an error.

## Registered scenes

Each entry is `<scene>_<row>_<column>.png`. Row and column give the zero-based upper left pixel on the registered grid. For example, `189227_098379_1024_2560.png` starts at row 1024 and column 2560 of `189227_098379.png`. Supply matching `A/<scene>.png`, `B/<scene>.png` and `label/<scene>.png` files. The script extracts only the listed windows into a new or empty flat root and verifies them.

```bash
python prepare_data.py --dataset xiongan --scenes scenes/xiongan --data-root tiles/xiongan --overlap
python prepare_data.py --dataset htcd --scenes scenes/htcd --data-root tiles/htcd --overlap
```

The round-trip test reconstructed the covered regions of each scene from the archived tiles and recropped all 6,715 pairs. All four split digests matched. This tests the coordinate convention and cropper. Independently obtained data still need the pixel check.

## Split audit

The archived `val` and `test` copies have identical filenames and bytes for both benchmarks. Train and test have disjoint filenames. Overlapping windows can still duplicate image content across sets.

```bash
python prepare_data.py --dataset xiongan --data-root data/xiongan --overlap
python prepare_data.py --dataset htcd --data-root data/htcd --overlap
```

For each tile the checker splits A, B and label into four quadrants. It matches by scene, absolute row, absolute column and the digest of all three pixel blocks. The last five columns count test tiles by number of matched quadrants.

| Dataset | Quadrant | Unique test locations | Also in train | 0 | 1 | 2 | 3 | 4 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| XiongAn | 256 × 256 | 487 | 0 | 413 | 0 | 0 | 0 | 0 |
| HTCD | 128 × 128 | 3,490 | 3,307 | 0 | 3 | 51 | 231 | 1,036 |

All 1,321 HTCD test tiles overlap training data. In 1,036 cases the union of training patches covers all four test quadrants. The reported HTCD accuracy measures this specific split. For geographically independent evaluation, partition source regions before tiling, reserve a separate validation set, retrain and report the new protocol. The quadrant test cannot detect the same landscape under different scene identifiers or coordinate systems.
