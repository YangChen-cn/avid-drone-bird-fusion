# 用可见光与红外图像区分无人机和飞鸟

线性支持向量机只需学习 **649 个参数**。双路门控 CNN 使用 **82,628 个参数**，在同一开发集上，宏平均 F1 比基线高 2.88 个百分点。这个项目比较四种方法，重点研究增加的参数用在哪里，以及它们在不同大小的目标上能换来什么。

**任务边界**　输入是同一帧中已标注目标的 RGB 和红外裁剪图，输出是鸟（0）或无人机（1）。需要已知目标框，不能在整片天空中自动找出目标。实验用于离线研究。

## 四种方法的横向对比

| 方法 | 拟合参数 | FP32 估算 | 开发宏 F1 |
|---|---:|---:|---:|
| HOG + 线性 SVM 基线 | 649 | 2.54 KiB | 88.65% |
| RGB 单路 CNN | 41,358 | 161.55 KiB | 88.58% |
| 红外单路 CNN | 41,142 | 160.71 KiB | 86.98% |
| 双路门控 CNN | 82,628 | 322.77 KiB | 91.53% |

门控层本身只有 258 个参数，增加的权重主要来自第二个编码器。SVM 仍需计算双路 HOG，参数量不能替代速度测试。以上均为 20 个开发视频的结果。原图目标不足 12 像素时，RGB 单路宏 F1 最高，达到 94.26%。分组依据是框宽高的几何平均值，未测实际距离。

[阅读参数推导与近、中、远景结果](docs/four.md) · [查看全部 16 行对比数据](docs/four_methods.csv)

## 从哪里开始

| 你想做什么 | 阅读入口 |
|---|---|
| 第一次运行 Python，安装依赖，下载数据 | [从空目录到第一次训练](docs/start.md) |
| 看懂框坐标、张量、卷积和门控 | [跟着一个样本读代码](docs/learn.md) |
| 训练 SVM、复核参数量和分组表 | [四种方法的复现实验](docs/four.md) |
| 了解早期概率平均、尺寸对照和失败案例 | [初步实验记录](docs/results.md) |
| 查看相关论文、竞赛说明 | [30 条参考资料](research/sources.md) |

## 已有数据时快速运行

在仓库根目录、已激活的 Python 3.11 虚拟环境里执行。没有数据时也能先运行单元测试。完整数据放在 `data/AVID`，运行时无需联网。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python research/audit.py
python -m src.four --svm-only
```

上面的命令先跑 SVM 基线。若希望直接生成完整对比表，可跳过最后一条命令，运行以下三组训练和汇总。已有同名训练目录且模型完整时，直接执行最后一行。

```bash
python -m src.train --run pilot --seed 17
python -m src.train --run pilot42 --seed 42
python -m src.train --run pilot73 --seed 73
python -m src.four
```

## 数据与使用范围

采用 [Dharini24/AVID](https://huggingface.co/datasets/Dharini24/AVID) 的公开训练和验证配对版，来自 [IEEE SPS VIP Cup 2025](https://signalprocessingsociety.org/community-involvement/vip-cup-2025-icip-2025) 的鸟与无人机数据。发布包标注 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)，请遵守各素材的条款并引用 [AVID 作者](https://arxiv.org/abs/2610.40949)及[原始数据作者 Svanström 等](https://doi.org/10.1016/j.dib.2021.107521)。本仓库不分发数据、训练权重或个人材料。

该版本共 32,040 对图像，35,952 个目标框，保留原始视频编号。两路图像可能有偏移。发布版没有提供可直接用于本实验的逐帧天气标签，原赛测试集也没有纳入。当前数字不能证明雾天、夜间或逆光效果。

## 目录

- `research/` 生成每个目标一行的索引，核验文件并统计尺寸。
- `src/data.py` 按视频划分、裁剪并缓存数据。
- `src/model.py` 定义三种网络，`src/train.py` 训练并保存检查点。
- `src/four.py` 拟合 SVM 并按原图目标大小生成四方法对比表。
- `src/report.py` 计算对照与逐视频结果，`src/predict.py` 复查一个目标。
- `tests/` 用合成数据检查坐标、划分、指标和模型分支。
- `runs/`、`cache/` 和 `data/` 在本地生成，不进入 Git。
