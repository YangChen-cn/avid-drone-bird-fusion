# 从空目录到第一次训练

目标是先验证环境，再用少量样本跑通训练和预测，最后重复完整实验。下面的命令每次执行一行。终端显示的路径、耗时和设备名称会因电脑而异。

## 1　找到项目根目录

新电脑先安装 Git 和 Python 3.11。打开终端，运行以下命令。已有这份项目的读者直接在编辑器中打开项目文件夹并新建终端，跳过克隆。

```bash
git clone https://github.com/YangChen-cn/avid-drone-bird-fusion.git
cd avid-drone-bird-fusion
git status
```

根目录下能看到 README.md、requirements.txt、src 和 tests。后续命令都在这里运行。Windows 可用 PowerShell 的 `Get-Location` 查看位置，macOS 或 Linux 用 `pwd`。

## 2　建立隔离环境

虚拟环境相当于本项目独用的一套 Python 包。第一次要创建，以后重新打开终端只需激活。

**macOS 或 Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
```

若 PowerShell 禁止脚本，可将下文的 python 替换为 `.venv\Scripts\python.exe`，无需修改系统策略。编辑器里也要选择这个环境的解释器。

**所有平台**

```bash
python -c "import sys; print(sys.executable)"
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, 'CUDA', torch.cuda.is_available(), 'MPS', torch.backends.mps.is_available())"
python -m unittest discover -s tests -v
```

第一行路径应含 .venv。CUDA 用于 NVIDIA GPU，MPS 用于支持该后端的 Mac，两项都是 False 仍可用 CPU。测试末尾应显示 OK。依赖版本取自实测的 Apple Silicon 环境，其他平台若没有对应的 PyTorch wheel，可按 [PyTorch 安装选择器](https://pytorch.org/get-started/locally/)选择匹配版本并记录差异。

## 3　准备公开数据

已有 data/AVID/images、labels、metadata 的读者直接做下一步核验。首次下载需要 [Git LFS](https://git-lfs.com/)，它负责把 Git 仓库中的小型指针换成真实图像。预留数 GB 给 Git、解码缓存和环境。不要把整个数据目录提交到自己的仓库。

```bash
git lfs version
git lfs install
git clone --no-checkout https://huggingface.co/datasets/Dharini24/AVID data/AVID
git -C data/AVID checkout --detach 1c265ab53fc190eacafd82af5bec18bb7a05e181
git -C data/AVID lfs pull
python research/verify_release.py
```

最后一步对照固定版本核验，要求保留数据集自己的 .git 目录。结果 mismatch_or_missing 应为 0。非 Git 方式下载的同版本文件可以直接执行下一节的解码核验。只使用图像、文本框和元数据，不需要打开 pickle 文件。

## 4　从标签生成样本

```bash
python research/audit.py
python research/profile_labels.py
python -m src.data
```

第一条命令逐张解码图像，检查框、视频交集和完全重复的文件，重建 research 下的两个 objects.csv。第二条生成尺寸分布和待人工核验的场景表。第三条把训练目标裁剪成小图，输出应为 `(32448, 64, 64, 4)`，即目标数、高、宽、通道。首次约写入 507 MiB。之后自动复用 cache/train.npy。如果手动换了原图或修改裁剪算法，请先移走 cache 目录再重建。

| 发布划分 | 视频 | 图像对 | 目标框 | 用途 |
|---|---:|---:|---:|---|
| train | 102 | 28,790 | 32,448 | 再分训练与开发 |
| val | 13 | 3,250 | 3,504 | 留待方案冻结后评估 |

核验文件完整性会读取 val，训练和模型选择不会使用 val。某帧有三只鸟时，对应三行样本。不能把图像对数和样本数互换。

## 5　先跑支持向量机基线

在根目录执行 `python -m src.four --svm-only`。它会使用全部内部训练目标，在 CPU 上提取双路 HOG 并拟合线性 SVM。看到 all 行的 parameters=649 后，去 runs/svm_baseline/comparison.csv 查看结果。想直接做四方法比较，也可以跳到第 6 节，最后统一拟合 SVM。

### 用少量样本练习神经网络训练

```bash
python -m src.train --run first --mode fusion --epochs 1 --limit 128
python -m src.report --run first
python -m src.predict --run first --index 0
```

第一条命令在内部训练集和开发集中各取每类至多 128 个目标，跑一轮。第二条统计已保存模型的成绩。第三条从开发集取第一个目标，使用 CPU 加载权重再预测一次。label 是真实类别，predicted 是模型判断。两者不同意味着一次分类错误，流程仍可能完全正常。只加载自己训练的权重。

## 6　完整复现

```bash
python -m src.train --run pilot --seed 17 --epochs 3
python -m src.report --run pilot
python -m src.train --run pilot42 --seed 42 --epochs 3
python -m src.report --run pilot42
python -m src.train --run pilot73 --seed 73 --epochs 3
python -m src.report --run pilot73
python -m src.four
```

最后一条命令生成 [四方法对比表](four.md)，前三组 report 命令另生成诊断结果。已有完整同名训练目录时跳过训练，直接运行 report 和 four。重新训练请换新名字，例如 repeat17。每次默认按 fusion、rgb、ir 顺序各训练三轮。切换训练种子只改变初始化、洗牌和翻转，视频划分种子固定为 42。不同硬件上末位数字可能不一致。

| 参数 | 含义 | 默认值 |
|---|---|---|
| --mode | all、rgb、ir、fusion 任选 | all |
| --run | 保存结果的子目录名 | pilot |
| --epochs | 遍历训练样本的轮数 | 3 |
| --batch | 一次更新使用的样本数 | 128 |
| --seed | 初始化和增强随机种子 | 17 |
| --limit | 每个内部划分、每类的样本上限，0 表示全部 | 0 |
| --device | cuda、mps、cpu | 按左侧顺序自动选择 |

### 读懂 runs/pilot

- config.json 记录设备、种子、样本量和开发视频。dev_indices.npy 对应训练索引中从 0 开始的数据行号，不计表头。
- fusion.json 等文件逐轮记录 loss、开发指标和耗时。每轮只在开发集宏平均 F1 创新高时更新相应 .pt 权重与 _dev.npy 分数。
- summary.json 来自 report，all 指全部开发框，8_to_lt16 指指定尺寸组。videos.csv 每行一个视频，各方法列是该视频的准确率。
- 中断训练后，已有最好权重仍能用于预测。当前脚本不保存优化器状态，不能从中断位置无损恢复。

## 7　遇到错误怎么办

| 现象 | 检查与处理 |
|---|---|
| No module named src | 回到根目录，用 python -m src.train 启动 |
| No module named torch | 检查 sys.executable，重新在该环境安装依赖 |
| UnidentifiedImageError | 检查 JPEG 是否只有约 130 字节。若为 LFS 指针，运行 git -C data/AVID lfs pull 再核验 |
| train_objects.csv missing | 先运行 python research/audit.py |
| FileExistsError | 用新 --run 名保留旧结果 |
| 内存不足或 MPS 操作不支持 | 先试 --batch 32，再试 --device cpu，使用新运行名 |
| 找不到 .pt | 确认运行名和模式相同，至少完成一轮后再预测 |
| 分数异常高 | 核对视频交集、文件名泄漏和尺寸基线，逐视频查看错误 |

接下来读[一个样本的完整路径](learn.md)，再对照[实测记录](results.md)。
