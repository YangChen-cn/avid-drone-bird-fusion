# 用可见光与红外图像区分无人机和飞鸟

用同一批已标注目标比较四种分类方法。**线性 SVM 参数最少，红外单路在本机最快，门控融合的五折总体宏 F1 最高。** 三个结论对应不同的选择标准。

**任务边界**　输入是同一帧中已标注目标的 RGB 和红外裁剪图，输出是鸟（0）或无人机（1）。需要已知目标框，不能在整片天空中自动找出目标。实验用于离线研究。

## 四种方法的参数和推理成本

| 方法 | 拟合参数 | 统一 FP32 折算 | 单目标 CPU 中位耗时 | 五折总体宏 F1 |
|---|---:|---:|---:|---:|
| 双路 HOG + 线性 SVM 基线 | **649** | 2.54 KiB | 504.875 μs | 86.439% |
| RGB 单路 CNN | 41,358 | 161.55 KiB | 176.958 μs | 79.975% |
| 红外单路 CNN | 41,142 | 160.71 KiB | **150.375 μs** | 86.276% |
| 双路门控 CNN | 82,628 | 322.77 KiB | 333.375 μs | **89.730%** |

- **参数量**　融合模型的门控层只有 258 个参数，大部分权重都在两个编码器里。表中统一按每个参数 4 字节估算。实际 SVM 使用双精度，权重共 5,192 字节。
- **耗时**　Apple M4、CPU 单线程、批量 1，从内存中的已解码图像和标注框计到输出类别。SVM 若已有特征只需 1.958 μs，完整流程还要计算双路 HOG。这里未计入解码和目标检测。[计时方法和 P95](docs/log/05-cost.md) · [实测表](docs/cost.csv)
- **识别表现**　训练发布集的 102 段视频按视频编号分五折。每个框只在外层计分一次，网络报告三个种子的均值。融合在近景和远景领先，红外单路在中景领先。景别由原图框大小近似，未测物理距离。官方验证集尚未计分。[完整结果与折间波动](docs/log/04-grouped.md) · [逐视频错误](docs/grouped_videos.csv)

![四方法的参数量与单目标耗时](docs/cost.svg)

## 为什么要按视频验证

[早期开发实验](docs/four.md)中，远景的 332 个无人机框里，234 个来自 DRONE_051161。只在计分时排除它，领先方法就从 RGB 变为融合。扩大到五折后，该段只占 2,702 个远景无人机框中的 234 个。保留或排除它，融合的远景宏 F1 都最高。不过，融合在五折的总体成绩中只有两折第一。

下一步对比原宽和半宽融合编码器，检查减少参数后能节省多少时间、哪些目标更容易漏判。四种主方法不变。

[推进计划与实验日志](docs/roadmap.md) · [原开发集敏感性检查](docs/log/01-video-support.md) · [每步记录模板](docs/log/template.md)

## 从哪里开始

| 你想做什么 | 阅读入口 |
|---|---|
| 第一次运行 Python，安装依赖，下载数据 | [从空目录到第一次训练](docs/start.md) |
| 看懂框坐标、张量、卷积和门控 | [跟着一个样本读代码](docs/learn.md) |
| 复现五折实验、回放和计时 | [固定划分](docs/log/03-protocol.md) · [训练和核验](docs/log/04-grouped.md) · [单框耗时](docs/log/05-cost.md) |
| 训练 SVM、复核参数量和原开发集分组表 | [四种方法的复现实验](docs/four.md) |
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

上面的命令先跑 SVM 基线。若希望生成早期 20 段开发视频的对比表，可跳过最后一条命令，运行以下三组训练和汇总。已有同名训练目录且模型完整时，直接执行最后一行。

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
- `src/folds.py` 固定视频分组，`src/grouped.py` 训练五折，`src/replay.py` 在 CPU 上复查。
- `src/grouped_results.py` 和 `src/grouped_plot.py` 生成表和图，`src/cost.py` 测速，`src/verify_grouped.py` 复核。
- `src/report.py` 计算对照与逐视频结果，`src/predict.py` 复查一个目标。
- `tests/` 用合成数据检查坐标、划分、指标和模型分支。
- `runs/`、`cache/` 和 `data/` 在本地生成，不进入 Git。
