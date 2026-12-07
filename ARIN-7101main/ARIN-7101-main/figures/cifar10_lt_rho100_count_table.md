# CIFAR-10-LT 类别数量（rho=100）

由 `scripts/eda_cifar10_lt.py` 根据冻结划分生成。整数 `class_counts` 与训练索引是准绳。

- seed = `42`
- train_indices_sha256 = `a778262d21fba1763b483217f30f3b17d1cff652fe2b9867192ffc3f37160fcc`
- 不平衡比 IR_i = n_max / n_i，n_max = 5000。
- 整体不平衡因子 rho = n_0 / n_9 = 100。
- 公式值是取整前的 `n_max * rho ** (-i / 9)`。中间类用四舍五入（0.5 向上）；n_0 与 n_9 按端点规则固定。

| 下标 | 类别 | 分组 | 原始训练集 | 公式值 | 长尾训练集 | 占比 | IR |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | airplane | Head | 5000 | 5000.0000 | 5000 | 40.30% | 1.0000 |
| 1 | automobile | Head | 5000 | 2997.4213 | 2997 | 24.15% | 1.6683 |
| 2 | bird | Head | 5000 | 1796.9068 | 1797 | 14.48% | 2.7824 |
| 3 | cat | Mid | 5000 | 1077.2173 | 1077 | 8.68% | 4.6425 |
| 4 | deer | Mid | 5000 | 645.7748 | 646 | 5.21% | 7.7399 |
| 5 | dog | Mid | 5000 | 387.1318 | 387 | 3.12% | 12.9199 |
| 6 | frog | Mid | 5000 | 232.0794 | 232 | 1.87% | 21.5517 |
| 7 | horse | Tail | 5000 | 139.1280 | 139 | 1.12% | 35.9712 |
| 8 | ship | Tail | 5000 | 83.4050 | 83 | 0.67% | 60.2410 |
| 9 | truck | Tail | 5000 | 50.0000 | 50 | 0.40% | 100.0000 |
|  | **Total** |  | 50000 |  | 12408 | 100% |  |

Head = the 3 classes with the most training samples; Tail = the 3 classes with the fewest; Mid = the remaining 4. Ties break toward the smaller class index (treated as more head-like).

官方测试集不参与欠采样：每类 1000 张，共 10000 张。
