# FreqHete 异源变化检测

[论文](https://doi.org/10.1016/j.patcog.2026.114393) · [English / BibTeX](README.md) · [权重清单](weights/README.md) · [数据准备](docs/data.md) · [复现记录](docs/reproduction.md) · [训练说明](docs/training.md)

输入同一地区配准后的两幅三通道图像，模型输出与原图同分辨率的二值变化掩码。黑色 0 表示未变化，白色 255 表示变化。两个主模型使用了不同的网络配置，推理时请保持 A、B 的顺序。

| 模型 | A → B | 测试对数 | 精确率 | 召回率 | F1 | 变化类 IoU | 权重 |
|---|---|---:|---:|---:|---:|---:|---|
| `xiongan` | 光学 → SAR | 413 | 81.31 | 85.28 | 83.25 | 71.30 | [下载雄安权重](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-xiongan.safetensors) |
| `htcd` | 卫星 → 无人机 | 1,321 | 93.13 | 97.22 | 95.13 | 90.72 | [下载 HTCD 权重](https://github.com/weiAI1996/FreqHete/releases/download/v1.0.0/freqhete-htcd.safetensors) |

以上为 PyTorch 1.10.0 + CUDA 11.3 全测试集推理结果，单位为百分比，与论文表 1、表 2 保留两位小数后一致。指标由全体测试像素的混淆矩阵计算，包含最后一个不满批次。

**解读范围**　原实验中两个数据集的 `val` 与 `test` 内容分别相同。HTCD 使用重叠裁剪，每张测试图块都有像素与训练集重合，无法用此结果衡量地理区域独立的泛化性能。可用 `prepare_data.py --overlap` [复核重叠情况](docs/data.md#split-audit)。

## 推理

公开发布包含上表的两份主模型权重。下载所需的文件，保留原文件名并放入 `weights/`。在项目根目录执行以下命令。已有合适的 Python 环境时可以跳过安装。[v1.0.0 发布页](https://github.com/weiAI1996/FreqHete/releases/tag/v1.0.0)

```bash
python -m pip install -r requirements.txt
(cd weights && sha256sum -c --ignore-missing SHA256SUMS)
python predict.py --profile xiongan --a optical.png --b sar.png --output change.png
python predict.py --profile htcd --a satellite --b uav --output predictions
```

第二条预测命令读取两个目录下的同名 PNG。无需标签或额外的骨干网络权重。输入需为 8 位三通道图像，两幅图尺寸相同，每边至少 64 像素。可加 `--device cpu`。推荐按训练时的大小分块，雄安 512 × 512，HTCD 256 × 256。已有的预测结果会受到覆盖保护。

## 复现实验

| 数据集 | 原作者下载链接 | 提取码 |
|---|---|---|
| 雄安（XiongAn） | [百度网盘](https://pan.baidu.com/s/1S3nu7Hf8DV1Leu_JVkarig) | `open` |
| HTCD | [百度网盘](https://pan.baidu.com/s/1cwlbQo5fAmlKkU1eMcGHww) | `n854` |

按照[数据说明](docs/data.md)把同名图像和标签分别放在 `data/xiongan/test/{A,B,label}` 和 `data/htcd/test/{A,B,label}`。对照论文使用 Python 3.8 及 [参考环境](requirements-reference.txt)。环境支持 CUDA 时，脚本自动选用 GPU。

```bash
python prepare_data.py --dataset xiongan --data-root data/xiongan --split test
python prepare_data.py --dataset htcd --data-root data/htcd --split test

python evaluate.py --profile xiongan --data-root data/xiongan --require-paper --output-dir outputs
python evaluate.py --profile htcd --data-root data/htcd --require-paper --output-dir outputs
```

如持有对应的存档消融权重，可用以下命令重新评测。

```bash
python evaluate.py --profile components --data-root data/xiongan --verify --output-dir ablations
python evaluate.py --profile frequency --data-root data/xiongan --verify --output-dir ablations
python analyze.py --input-dir ablations
```

- `prepare_data.py` 核对解码后的像素摘要。`evaluate.py --verify` 核对权重、样本清单、尺寸及复测百分数，另列论文差值。`--exact-counts` 进一步核对汇总混淆矩阵。`--require-paper` 还要求论文中有记录的精度字段逐项一致。
- `--output-dir` 下每个配置生成 `metrics.json` 和 `per_tile.csv`。加 `--save-masks` 可保存掩码。重复运行时请使用新的输出目录。
- 表 3 的 `interaction-only` 实测 F1 为 81.788404%，四舍五入为 81.79%，论文印为 81.78%。对这一项使用 `--require-paper` 将返回失败。表 4 的 8 个配置使用单独的训练预算，默认配置 `freq-low` 的 IoU 为 69.75%。
- PyTorch 2.9.1 + CUDA 12.8 下 HTCD 的 IoU 为 90.714515%，按两位小数显示为 90.71%。可用 `--verify --reference torch291` 对照该环境的实测记录。
- 无需数据和权重即可执行 `python analyze.py`，用附带的逐图计数重算配对自助法置信区间及固定模型的五折评测。`python -m unittest discover -s tests -v` 运行 CPU 测试。

## 训练和许可

训练示例、历史配置与论文描述的差异见[训练说明](docs/training.md)。复现表 1 和表 2 使用已训练的主模型权重。重新训练的分数会随初始化、数据顺序和软件环境变化。

作者拥有授权权利的代码与[清单中的模型权重](weights/SHA256SUMS)均采用 [MIT 许可](LICENSE)。数据集、论文、第三方软件及原始预训练骨干各自遵循其许可。
