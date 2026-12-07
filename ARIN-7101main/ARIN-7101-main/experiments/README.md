# 实验运行说明

安装根目录 README 中的依赖后，在仓库根目录运行：

~~~bash
python scripts/prepare_cifar10_lt.py --check
python -m experiments.train_baseline --rho 100 --epochs 20
python -m experiments.augmentation --rho 100 --epochs 20
python -m experiments.main_experiment main --output experiments/results/rerun/main
python -m experiments.main_experiment sensitivity --output experiments/results/rerun/sensitivity
python -m experiments.main_experiment cv --output experiments/results/rerun/cv
~~~

独立基线和增强训练把指标追加到 results/summary.csv。成员 C 的四组方法均从头训练，共用增强规则、冻结的数据划分和同折种子。分类器的两次独立 Dropout 产生两组预测；R-Drop 在两次交叉熵的平均值上加 α 倍的对称 KL，Dropout 对照组取 α=0。默认 seed=42、batch size=128、AdamW 学习率 0.001、weight decay=0.0001。

| 阶段 | 划分与产物 |
| --- | --- |
| main | 完整长尾训练集训练，在均衡官方测试集评估。scores.csv 的 fold=0 是占位编号。 |
| sensitivity | 固定第一折验证，其余折训练，分别扫描 ε 和 α。输出 scores.csv 和 sensitivity.png。 |
| cv | 每折轮流验证，输出逐折 scores.csv、均值与样本标准差 cv_summary.csv，以及同折差值 paired_comparison.csv。 |
| pilot | 第二折训练、第一折验证，用于小规模试跑。 |

四阶段的默认目录分别为 experiments/results/augmented/<阶段>/。仓库已包含 main、sensitivity 和 cv 的运行结果；重跑时指定新的空目录，例如：

~~~bash
python -m experiments.main_experiment main --output experiments/results/augmented/main_repeat
~~~

复画已有曲线可执行：

~~~bash
python -m experiments.plot_sensitivity experiments/results/augmented/sensitivity/scores.csv my_sensitivity.png
~~~
