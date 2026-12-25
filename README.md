# 用可见光与红外图像区分无人机和飞鸟

同一只远处的鸟，在可见光中可能只剩一个轮廓，在红外中可能只是一个亮点。两张图一起看，能否减少误报？这个项目用 PyTorch 比较单路分类、双路特征融合和两个模型的概率平均。

**任务边界**　输入是同一帧中已标注目标的 RGB 和红外裁剪图，输出是鸟（0）或无人机（1）。需要已知目标框，不能在整片天空中自动找出目标。实验用于离线研究。

## 首轮结果

三次训练共用 20 个开发视频。门控融合平均宏 F1 为 **91.53%**，概率平均为 **91.11%**，RGB 单路为 **88.58%**。在较小目标组中，概率平均略高。详见[各次成绩和失败案例](docs/results.md)。这些是开发集数字，尚未在保留验证集上评分。

## 从哪里开始

| 你想做什么 | 阅读入口 |
|---|---|
| 第一次运行 Python，安装依赖，下载数据 | [从空目录到第一次训练](docs/start.md) |
| 看懂框坐标、张量、卷积和门控 | [跟着一个样本读代码](docs/learn.md) |
| 查看本次开发集结果与局限 | [初步实验记录](docs/results.md) |
| 查看相关论文、竞赛说明 | [参考资料](research/sources.md) |

## 已有数据时快速运行

在仓库根目录、已激活的 Python 3.11 虚拟环境里执行。没有数据时也能先运行单元测试。完整数据放在 `data/AVID`，运行时无需联网。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python research/audit.py
python -m src.train --run first --mode fusion --limit 128 --epochs 1
python -m src.report --run first
python -m src.predict --run first --index 0
```

小样本运行只检查流程。完整的初步实验使用全部内部训练对象，按源视频划分开发集。新实验请换一个运行名，已有目录不会被覆盖。

```bash
python -m src.train --run experiment17 --epochs 3 --seed 17
python -m src.report --run experiment17
```

## 数据与使用范围

采用 [Dharini24/AVID](https://huggingface.co/datasets/Dharini24/AVID) 的公开训练和验证配对版，来自 [IEEE SPS VIP Cup 2025](https://signalprocessingsociety.org/community-involvement/vip-cup-2025-icip-2025) 的鸟与无人机数据。发布包标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，请遵守各素材的条款并引用 [AVID 作者](https://arxiv.org/abs/2610.40949)及[原始数据作者 Svanström 等](https://doi.org/10.1016/j.dib.2021.107521)。本仓库不分发数据、训练权重或个人材料。

该版本共 32,040 对图像，35,952 个目标框，保留原始视频编号。两路图像可能有偏移。发布版没有提供可直接用于本实验的逐帧天气标签，原赛测试集也没有纳入。当前数字不能证明雾天、夜间或逆光效果。

## 目录

- `research/` 生成每个目标一行的索引，核验文件并统计尺寸。
- `src/data.py` 按视频划分、裁剪并缓存数据。
- `src/model.py` 定义三种网络，`src/train.py` 训练并保存检查点。
- `src/report.py` 计算对照与逐视频结果，`src/predict.py` 复查一个目标。
- `tests/` 用合成数据检查坐标、划分、指标和模型分支。
- `runs/`、`cache/` 和 `data/` 在本地生成，不进入 Git。
