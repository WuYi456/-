# CIFAR-10-LT 类别数量（rho=10）

由 `scripts/eda_cifar10_lt.py` 根据冻结划分生成。整数 `class_counts` 与训练索引是准绳。

- seed = `42`
- train_indices_sha256 = `f7e4085397471be1a6f5eb6350d5ba8e47522806ee9c19a0c5bac23a8c6eeb91`
- 不平衡比 IR_i = n_max / n_i，n_max = 5000。
- 整体不平衡因子 rho = n_0 / n_9 = 10。
- 公式值是取整前的 `n_max * rho ** (-i / 9)`。中间类用四舍五入（0.5 向上）；n_0 与 n_9 按端点规则固定。

| 下标 | 类别 | 分组 | 原始训练集 | 公式值 | 长尾训练集 | 占比 | IR |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | airplane | Head | 5000 | 5000.0000 | 5000 | 24.47% | 1.0000 |
| 1 | automobile | Head | 5000 | 3871.3184 | 3871 | 18.94% | 1.2917 |
| 2 | bird | Head | 5000 | 2997.4213 | 2997 | 14.67% | 1.6683 |
| 3 | cat | Mid | 5000 | 2320.7944 | 2321 | 11.36% | 2.1542 |
| 4 | deer | Mid | 5000 | 1796.9068 | 1797 | 8.79% | 2.7824 |
| 5 | dog | Mid | 5000 | 1391.2797 | 1391 | 6.81% | 3.5945 |
| 6 | frog | Mid | 5000 | 1077.2173 | 1077 | 5.27% | 4.6425 |
| 7 | horse | Tail | 5000 | 834.0503 | 834 | 4.08% | 5.9952 |
| 8 | ship | Tail | 5000 | 645.7748 | 646 | 3.16% | 7.7399 |
| 9 | truck | Tail | 5000 | 500.0000 | 500 | 2.45% | 10.0000 |
|  | **Total** |  | 50000 |  | 20434 | 100% |  |

Head = the 3 classes with the most training samples; Tail = the 3 classes with the fewest; Mid = the remaining 4. Ties break toward the smaller class index (treated as more head-like).

官方测试集不参与欠采样：每类 1000 张，共 10000 张。
