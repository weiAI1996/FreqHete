# Model weights

The public release provides the two main model checkpoints for XiongAn and HTCD. Save the downloaded checkpoint in this directory with its original filename. For example, `predict.py --profile xiongan` reads `weights/freqhete-xiongan.safetensors`. [Release v1.0.0](https://github.com/weiAI1996/FreqHete/releases/tag/v1.0.0)

| Table | Profile | Epoch (zero-based) | Setting | Public download |
|---|---|---:|---|---|
| 1, 3 | `xiongan` | 256 | Optical / SAR, style embedding and frequency interaction | [freqhete-xiongan.safetensors](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-xiongan.safetensors) |
| 2 | `htcd` | 546 | Satellite / UAV, gated style and geometry-aware interaction | [freqhete-htcd.safetensors](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-htcd.safetensors) |
| 3 | `baseline` | 136 | Both modules disabled | — |
| 3 | `style-only` | 356 | Style statistics embedding | — |
| 3 | `interaction-only` | 370 | Frequency domain interaction | — |
| 4 | `freq-low` | 52 | Controlled default, low-pass square, r = 0.25 | — |
| 4 | `freq-high` | 54 | Complement of the default square | — |
| 4 | `freq-mid` | 74 | Mid-frequency annulus | — |
| 4 | `freq-full` | 130 | Full spectrum | — |
| 4 | `freq-r010` | 121 | Low-pass square, r = 0.10 | — |
| 4 | `freq-r040` | 131 | Low-pass square, r = 0.40 | — |
| 4 | `freq-circle` | 129 | Matched circular passband | — |
| 4 | `freq-gaussian` | 74 | Matched Gaussian mask | — |

The ablation profiles are documented for reference. Run `python analyze.py` from the project root to recompute the reported statistics using the bundled per-tile counts.

## Integrity

Verify the downloaded checkpoints from the project root.

```bash
(cd weights && sha256sum -c --ignore-missing SHA256SUMS)
```

Each file contains the tensors and buffers used by its model, plus the `freqhete-v1` format tag, profile and epoch. The export retained the trained tensor values and dtypes, renamed keys and removed unused branches. Optimizer state, Python objects, raw training checkpoints and external backbone files are excluded.

The loader checks [SHA-256](SHA256SUMS) for the default release files, verifies the profile tag and requires an exact state dictionary match. To use your own training output, pass `--weights runs/my-run/best.safetensors` with the same `--profile`. Evaluation with `--verify` always requires the release hash. [Reference records](../results/reference.json) contain the **original** checkpoint fingerprints for provenance. Those hashes differ from the exported SafeTensors file hashes.

The authors license the checkpoints under the [MIT License](../LICENSE). Keep a copy of that license with any redistributed weights.
