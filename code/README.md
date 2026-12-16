# 代码说明

Python 3.9。核心依赖：numpy、pyarrow、scipy、matplotlib；端到端一项另需 onnxruntime（见根目录 `requirements.txt`）。

## 目录约定

代码假定数据与结果在 `code/` 的同级目录：

```
<包根>/
├── code/      本目录
├── data/      hotpot_dev_distractor_v1.parquet
├── results/   逐题记录与区间输出（已附）
├── models/    ONNX 权重（仅端到端需要）
└── figures/   图 3、图 4、图 5 输出位置
```

## 文件

| 文件 | 作用 |
|---|---|
| `common.py` | parquet 读取、句级切分、BM25 与 IDF 统计 |
| `graph.py` | 段落图：实体 IDF 加权 Jaccard 0.45 + 标题互引 0.35 + TF-IDF 余弦 0.20，阈值 0.02；PPR（α=0.6，15 次迭代） |
| `selectors.py` | BM25、TF-IDF、BM25+MMR、Graph-BM25、IG-Graph 五种策略，三种消融、两组强制权重与仅 IG 配置 |
| `metrics.py` | 段落召回、句召回、冗余率、词数、答案可得性 |
| `eval_selectors.py` | 500 题抽样（种子 20261203）、11 种变体 × K∈{3,5}，写 `results/selector_rows_ig.json` 与 `results/results_ig.json` |
| `tune_selector.py` | 150 题上的调参网格（20 组主网格 + 9 组局部搜索，去除 1 组重合后共 28 组；不评估留出集；IDF、实体与图在 500 题上统计且不含金标），写 `results/best_params_ig.json` 与 `results/ig_tune_log.json` |
| `bootstrap_ci.py` | 按题配对 bootstrap（4000 次），输出图 3、图 4 对应区间与按题型分解（`results/type_ci.json`）的区间 |
| `e2e_ci.py` | 端到端 F1/EM 的配对区间（IG-Graph、Graph-BM25 对 BM25，以及 IG-Graph 对 Graph-BM25；读取已附的逐题记录，不需模型） |
| `graph_stats.py` | 第 4.2 节的图规模：每题 10 节点、阈值 0.02 后的边数、密度与度数；写 `results/graph_stats.json` |
| `review_checks.py` | 补充量：池内概率 $P$、条件入选率 $L$ 与存活率 $\rho$，选中集合构成、候选覆盖与完整证据召回，端到端四组补齐分解与贡献，AIC–F1 交叉，题干项的差值之差，$\beta$ 敏感性；写 `results/review_checks.json` |
| `run_e2e.py` | 端到端打包与阅读器评测；`--dry-run` 可在无权重时复算 AIC/SIC 并与已附记录逐行比对，F1/EM 需下面的 ONNX 权重 |
| `onnx_reader.py` | WordPiece 分词与 ONNX SQuAD2 阅读器（自带分词，不依赖 transformers） |
| `fig_selector.py` | 图 3 同池对照总览、图 4 组件消融与图 5 端到端/诊断（灰阶） |

## 运行

```bash
python code/tune_selector.py
python code/eval_selectors.py
python code/bootstrap_ci.py
python code/fig_selector.py
python code/e2e_ci.py
python code/review_checks.py
```

`results/` 中已附本次运行的逐题记录，因此 `bootstrap_ci.py`、`e2e_ci.py`、`review_checks.py` 与 `fig_selector.py` 无需重新下载模型即可复算论文中的均值与区间（`review_checks.py` 需要 parquet 与逐题记录一起才能复算 $P$ 与 $L$）；`eval_selectors.py` 与 `tune_selector.py` 需要 `data/hotpot_dev_distractor_v1.parquet`（HotpotQA 官方 dev distractor，7405 题）。

## 端到端（第 5.5 节）

```bash
python code/run_e2e.py --model bert   --budget 224 --k 3
python code/run_e2e.py --model distil2 --budget 224 --k 3
```

无权重时可先校验打包与诊断（不写文件）：

```bash
python code/run_e2e.py --model bert --budget 224 --k 3 --dry-run
```

该命令重放 1400 条记录（4 策略 × 350 题）的打包与 AIC/SIC 计算，并与已附的 `selector_e2e_bert_b224.jsonl` 逐行比对；当前结果为 0 处不一致。

权重放置：

```
models/bert-squad2-onnx/model_quantized.onnx      + vocab.txt
models/distilbert-squad2b-onnx/model_quantized.onnx（或 model.onnx）+ vocab.txt
```

两个 checkpoint 见 `SOURCES.md` 第 2 节；文件体积较大，未随包分发。脚本按 `(strategy, qid)` 断点续跑，重复执行不会覆盖已有记录。

## 复现口径

- 抽样：`random.seed(20261203)` 后 `random.sample(data, 500)`，前 150 题调参、后 350 题留出。
- 区间：按 `qid` 配对重抽 4000 次，取 2.5% 与 97.5% 分位；`numpy.random.default_rng(20261203)`。
- 冗余率：`1 − |∪T_t| / Σ|T_t|`，`T_t` 为段落内容词集。
- 段落召回：金标两段各计 0.5。
