# 面向不平衡图像分类的统计正则化与数据增强研究

**Statistical Regularization and Data Augmentation for Imbalanced Image Classification**

ARIN 7101 Statistics in Artificial Intelligence 课程项目。项目在 CIFAR-10-LT 上比较数据增强、标签平滑、Dropout 和 R-Drop，提供可复现的数据划分、训练脚本及实验结果。

原始图像不进入 Git。克隆仓库后在本机下载官方 CIFAR-10，再按已提交的索引取样


## 实验与结果

使用 ResNet-18，在不平衡比 ρ=100、训练 20 轮的设置下比较四种方法。下表来自同一次 [四组主实验](experiments/results/augmented/main/scores.csv)，训练时统一使用随机裁剪与水平翻转，在均衡官方测试集评估。

| 方法 | Accuracy | Macro F1 | Tail F1 |
| --- | ---: | ---: | ---: |
| 普通交叉熵 | 59.31% | 0.5816 | 0.4892 |
| 标签平滑（ε=0.1） | 60.14% | 0.5889 | 0.4922 |
| Dropout（p=0.3） | 64.80% | 0.6397 | 0.5631 |
| R-Drop（p=0.3，α=1） | 64.17% | 0.6328 | 0.5811 |

R-Drop 在官方测试集上的 Tail F1 最高。长尾训练集内部的[分层五折验证](experiments/results/augmented/cv/cv_summary.csv)中，其 Tail F1 为 0.2852 ± 0.0685，低于 Dropout 的 0.3206 ± 0.1088。两种评估的类别分布和训练集大小不同。另见[参数敏感性曲线](experiments/results/augmented/sensitivity/sensitivity.png)、[独立基线与增强实验](experiments/results/summary.csv)及[运行说明](experiments/README.md)。

## 为什么用 CIFAR-10-LT

CIFAR-10 是 10 类、32×32 的彩色图像，类别顺序固定，便于和文献对照。官方训练集每类 5000 张，测试集每类 1000 张。只在训练集上按指数长尾减少样本，测试集保持官方均衡、不改顺序，这样整体准确率不会把少数类的问题藏起来，也比较不容易把测试图像漏进训练。

不平衡只按类别下标施加：下标 0（airplane）是头部，下标 9（truck）是尾部。类别不会被随机重排。因此视觉上相近的类会落在不同分组，例如 automobile（Head）和 truck（Tail），deer（Mid）和 horse（Tail），airplane（Head）和 ship（Tail）。后面看错分时可以用这一点。

## 划分协议

类别顺序（官方顺序）：

`airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck`

训练集类别 i 的样本数：

```text
n_i = n_max * rho ** (-i / (C - 1))
C = 10
n_max = 5000
i = 0, 1, ..., 9
```

整数规则：

- `n_0 = 5000`
- `n_9 = n_max / rho`。rho=10 时是 500，rho=100 时是 50
- 中间类 `i = 1..8` 对公式值做四舍五入，0.5 向上，也就是 `floor(x + 0.5)`，不是 Python 内置 `round` 的银行家舍入

例如 rho=10、`i = 3`（cat）时，公式值约为 2320.7944，保留 2321 张。

默认 rho=10，同时冻结 rho=100。后面的实验只改配置里的 rho，不再临时重抽样。抽样种子固定为 **seed = 42**。

抽样过程：一个 `random.Random(42)` 按类别 0 到 9 依次打乱该类在官方训练集中的全部索引。打乱是 Fisher–Yates，并且只用 `random()`，这样不依赖会随 Python 版本变化的 `random.shuffle`。然后保留前 `n_i` 个，再按升序写入 JSON。索引指向 torchvision 官方顺序里的位置（`data_batch_1` 到 `data_batch_5` 依次拼接后的 `0..49999`）。

同一个 seed 下，`n_i` 不改变打乱本身，只决定保留前多少张。因此 rho=100 每个类别保留的索引，是 rho=10 对应类别索引的子集。

`data/splits/cifar10_lt_rho10.json` 和 `data/splits/cifar10_lt_rho100.json` 里的整数计数和训练索引是准绳。重新运行 prepare 应得到同一文件；若 `git diff` 出现索引变化，不要提交，先查本地数据是不是官方 CIFAR-10。

部分公开实现（例如 LDAM 的 CIFAR-10-LT 代码）对中间项使用向零截断 `int()`。本仓库的四舍五入在少数类别上会多 1 张：rho=10 的 cat / deer / ship 为 2321 / 1797 / 646，rho=100 的 bird / deer 为 1797 / 646。实验以本仓库 JSON 里的计数为准。

官方测试集完全不欠采样：每类 1000 张，共 10000 张，顺序保持官方顺序。测试图像和训练图像来自两个不同的官方划分，长尾构造不会从测试集里抽图像。

## Head / Mid / Tail

分组按**长尾训练集的样本数**，不按类别名字：

- **Head**：样本最多的 3 个类
- **Tail**：样本最少的 3 个类
- **Mid**：剩下的 4 个类

样本数相同则下标较小的类更靠近 Head。

rho=10 和 rho=100 的计数都严格递减，所以两组的类别组成相同：

| 分组 | 类别 |
| --- | --- |
| Head | airplane, automobile, bird |
| Mid | cat, deer, dog, frog |
| Tail | horse, ship, truck |

后续 Overall Accuracy、Macro F1 之外，Head 与 Tail 的平均 F1 都用这个分组。

## 期望类别数量

原始训练集每类都是 5000。IR 是 `n_0 / n_i`。

| 下标 | 类别 | 分组 | rho=10 | rho=10 IR | rho=100 | rho=100 IR |
| ---: | --- | --- | ---: | ---: | ---: | ---: |
| 0 | airplane | Head | 5000 | 1.0000 | 5000 | 1.0000 |
| 1 | automobile | Head | 3871 | 1.2917 | 2997 | 1.6683 |
| 2 | bird | Head | 2997 | 1.6683 | 1797 | 2.7824 |
| 3 | cat | Mid | 2321 | 2.1542 | 1077 | 4.6425 |
| 4 | deer | Mid | 1797 | 2.7824 | 646 | 7.7399 |
| 5 | dog | Mid | 1391 | 3.5945 | 387 | 12.9199 |
| 6 | frog | Mid | 1077 | 4.6425 | 232 | 21.5517 |
| 7 | horse | Tail | 834 | 5.9952 | 139 | 35.9712 |
| 8 | ship | Tail | 646 | 7.7399 | 83 | 60.2410 |
| 9 | truck | Tail | 500 | 10.0000 | 50 | 100.0000 |
|  | **Total** |  | **20434** |  | **12408** |  |

测试集两档 rho 都是每类 1000、合计 10000。带公式原值和占比的表在 `figures/cifar10_lt_rho10_count_table.md` 与 `figures/cifar10_lt_rho100_count_table.md`。

## 安装

在仓库根目录执行。需要 Python 3.12 及以上。当前锁定的 `numpy==2.5.4` 从 CPython 3.12 起才有 wheel；`torch==2.15.0`、`matplotlib==3.11.2` 和 `pillow==13.0.0` 从 3.11 起有 wheel。安装这套依赖用 Python 3.12+。

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
pip install -e . --no-deps
```

只做数据准备时可以用 CPU 版 PyTorch，下载更小：

```bash
pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
pip install numpy==2.5.4 matplotlib==3.11.2 pillow==13.0.0
pip install -e . --no-deps
```

`scripts/` 会把仓库根目录加进 `sys.path`，所以 prepare、EDA 和 smoke check 在未执行 `pip install -e .` 时也能跑。训练和实验脚本放在 `experiments/`，不要写在仓库根目录。这些脚本用 `import arin7101`，需要上面的 editable install，或者在仓库根目录执行 `export PYTHONPATH=.`。

## 运行

```bash
python scripts/prepare_cifar10_lt.py
python scripts/eda_cifar10_lt.py --rho 10 100
python scripts/smoke_cifar10_lt.py
python scripts/prepare_cifar10_lt.py --check
python -m unittest tests.test_protocol
```

`python -m unittest tests.test_protocol` 也会在 GitHub Actions 里对 pull request 和 `main` 的 push 运行。这个 CI 只跑协议单元测试，不下载 CIFAR-10。

`prepare_cifar10_lt.py` 会把官方 CIFAR-10（压缩包约 170MB）下载到 `data/raw/`，写出 rho=10 和 rho=100 的划分，并在终端打印类别计数表。torchvision 会校验官方压缩包的 MD5（`c58f30108f718f92721af3b95e74349a`）。`--check` 只比对已提交的 JSON 和一次重新抽样，不改文件。

`eda_cifar10_lt.py` 默认只画 rho=10。它会写：

- `figures/cifar10_lt_rho{rho}_class_hist.png`：原始训练集和长尾训练集的类别数量对比
- `figures/cifar10_lt_rho{rho}_count_table.md` 与同名 `.csv`：不平衡比表
- `figures/cifar10_lt_rho{rho}_samples.png`：每类 8 张长尾训练样本
- `figures/cifar10_lt_rho{rho}_pixel_stats.md`：分辨率、通道均值和标准差
- `figures/cifar10_lt_rho{rho}_pixel_mean_hist.png`：Head / Mid / Tail 的图像平均亮度分布

样本图使用独立的 `random.Random(42)`，只决定图上显示哪几张，不改变划分。本地还没有图像时，可以先加 `--counts-only` 写出直方图和计数表。

官方训练集把像素缩放到 [0, 1] 后，通道均值是 R 0.4914、G 0.4822、B 0.4465，总体标准差是 0.2470、0.2435、0.2616。长尾子集的均值和各类均值写在 `figures/cifar10_lt_rho10_pixel_stats.md`。图像分辨率全部是 32×32 RGB。

`smoke_cifar10_lt.py` 检查两档 rho 的长度、标签计数、测试集是否仍为官方顺序，以及重新抽样是否和 JSON 一致。它不训练模型。

## 后续实验怎么按 rho 加载

```python
from torchvision import transforms
from arin7101 import CIFAR10LT

train_transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
])

# rho=10 或 rho=100，读取 data/splits 里已经冻结的索引
train_set = CIFAR10LT(root="data/raw", rho=10, train=True, transform=train_transform)
test_set = CIFAR10LT(root="data/raw", rho=10, train=False, transform=transforms.ToTensor())

train_set.train_class_counts   # 长尾训练集各类数量
train_set.groups               # {"head": [0, 1, 2], "mid": [...], "tail": [7, 8, 9]}
```

`train=False` 时无论 rho 取 10 还是 100，图像都是完整的官方测试集，顺序也不变。rho 只决定附带哪一份训练集计数和 Head / Mid / Tail 分组。第一次使用前需要先运行 prepare，或者在构造时传入 `download=True`。

## 目录

```text
arin7101/                 划分协议、像素统计、CIFAR10LT
scripts/prepare_cifar10_lt.py
scripts/eda_cifar10_lt.py
scripts/smoke_cifar10_lt.py
data/splits/              已提交的冻结索引
data/raw/                 本机 CIFAR-10，不提交
figures/                  EDA 图和计数表
tests/test_protocol.py
experiments/              Baseline 等训练脚本放这里，不要放在仓库根目录
.github/workflows/        协议单元测试，不下载 CIFAR-10
requirements.txt
```

## 来源

图像来自官方 CIFAR-10：Alex Krizhevsky, *Learning Multiple Layers of Features from Tiny Images*, University of Toronto, 2009。页面是 <https://www.cs.toronto.edu/~kriz/cifar.html>。下载由 torchvision 完成。

本仓库只保存划分协议、索引、EDA 图和代码，不重新分发 CIFAR-10 图像。划分规则、Head / Mid / Tail 定义和后续实验设计是本组的工作；CIFAR-10 本身和 PyTorch / torchvision 不是本组编写的。

## 不要提交原始数据

`data/raw/` 里的 `cifar-10-python.tar.gz` 和 `cifar-10-batches-py/` 已经被 `.gitignore` 排除。不要用 `git add -f` 把它们加进仓库，也不要把压缩包或批次文件拷到其他目录再提交。提交前看一下 `git status`，应只出现代码、`data/splits/`、`figures/` 和文档。

四人共用的是 `data/splits/` 里的索引。本地图像删了可以重新下载，不要把原始数据推进 Git。
