# Training

The released checkpoints are the reference for paper evaluation. The training entry point implements the archived configurations with a common model, input pipeline and evaluation loop. Its defaults follow the available scripts, logs and weights. They differ from the manuscript's general training description. The release was checked with short training runs, reloading and prediction on both supported stacks. Full training was not repeated for this release.

## Commands

Prepare the [training and validation tiles](data.md). The examples use a separate `val/` folder. In a split-directory layout with only the original train/test folders, specify `--val-split test` to reproduce the archived use of the evaluation set for selection. With a flat benchmark root the val manifest resolves to the test list. Use an independent validation split for new experiments.

```bash
python train.py --profile xiongan --data-root data/xiongan --output-dir runs/xiongan
python train.py --profile htcd --data-root data/htcd --output-dir runs/htcd \
  --backbone pretrained/resnet18-imagenet.pth

python train.py --profile freq-low --data-root data/xiongan --output-dir runs/freq-low \
  --backbone pretrained/resnet18-imagenet.pth
```

Use any [single profile](../weights/README.md) to train one model. Each run uses a fresh output directory. `config.json` records arguments, `history.jsonl` gives per-epoch loss and validation statistics, `best.safetensors` stores the best validation change-IoU and `last.safetensors` stores the final epoch. Epoch indices start at zero. These files contain model state only. For example, evaluate a newly trained model with

```bash
python evaluate.py --profile xiongan --data-root data/xiongan \
  --weights runs/xiongan/best.safetensors --output-dir runs/xiongan/eval
```

## Recipes

| Profiles | Input | Epoch budget | Initial LR | Initialization | Copy-Paste |
|---|---:|---:|---:|---|---:|
| `xiongan`, `baseline`, `style-only`, `interaction-only` | 512 | 400 | 0.0005 | Random | 0 |
| `htcd` | 256 | 600 | 0.0001 | ImageNet | 0.5 |
| Eight `freq-*` experiments | 512 | 150 | 0.0005 | ImageNet | 0 |

- Default optimizer is AdamW, betas 0.9 and 0.999, weight decay 0.01, cosine annealing to zero, batch size 8, seed 666. Training drops the last incomplete batch. Validation and evaluation always include every example.
- The input pipeline flips both axes independently, rescales to 1.0–1.2 times the target size, crops and blurs. A, B and label share the same spatial transform, with nearest-neighbor resampling for masks. The HTCD recipe first pastes the changed pixels from a positive training pair into both observations and their label with the listed probability.
- The main XiongAn network and Table 3 use independent deep-stem ResNet-18 encoders. The A encoder can transfer B's channel statistics to filtered A features. The decoder can combine the original paired maps with their phase/magnitude exchanges. The archived HTCD and Table 4 models additionally use multiscale style gates and edge-conditioned attention. See [profiles](../freqhete/profiles.py), [encoder](../freqhete/encoder.py) and [decoder](../freqhete/decoder.py).
- The 150-epoch Table 4 comparison has its own controlled default. Changing only the frequency filter on the Table 1 checkpoint does not reproduce that experiment.

## Initialization

The optional [deep-stem ResNet-18](https://github.com/CSAILVision/semantic-segmentation-pytorch/blob/master/mit_semseg/models/resnet.py) has three 3 × 3 stem convolutions. A standard 7 × 7 stem is incompatible. Obtain the corresponding ImageNet weights separately under the provider's terms. No third-party initialization file is distributed or downloaded automatically.

The historical `resnet18-imagenet.pth` is accepted only with SHA-256
`3c787a3a9d963f418e3ad7975a9040f5d3acfe8c38dd8da278b54ea56fb9d1b0`.
A compatible `.safetensors` file can also be supplied with the original encoder keys (`conv1.weight`, `bn1.weight`, `layer1.0.conv1.weight`, etc.). Initialization copies shared backbone tensors into both encoders and leaves the style and decoder layers at their own initializations. Specify `--from-scratch` to explicitly skip pretraining. A run without the expected initialization changes the recipe.

## Objective and differences from the manuscript

Both objectives use weights 0.2 for unchanged pixels and 0.8 for changed pixels, smoothing 1e−5, and coefficients 100 for cross-entropy and 100 for Dice.

- `--objective archive` preserves the original weighted-mean cross-entropy. The archived Dice code slices the two-channel one-hot target to its first channel and broadcasts that background mask across both predicted channels. It pools pixels and samples before averaging the two scores. This behavior is intentional for compatibility. The loss and gradients were checked against both original implementations on synthetic batches.
- `--objective paper` divides weighted cross-entropy by the pixel count and computes foreground Dice per image, then averages over the batch. This implements the printed loss equations.

The manuscript describes a general 400-epoch linear schedule starting at 0.0002 and also mentions rotations and color transforms. The table above records the release defaults. To study the stated optimization settings, pass `--epochs 400 --lr 0.0002 --schedule linear --objective paper`. These flags leave the documented augmentation pipeline unchanged.

Historical training logs could omit a partial validation batch. The cleaned loader keeps all validation tiles and uses a stable order. The checkpoint exports also omit unused modules. Initialization order, random augmentation, validation coverage, GPU kernels and library versions can affect which epoch is selected. Treat any newly trained checkpoint as a separate experiment.
