# 代码说明

Python 3.9。依赖在根目录 `requirements.txt`，端到端实验另外需要 `onnxruntime`。

代码默认从 `code/` 的上一级找文件：

```
data/hotpot_dev_distractor_v1.parquet
results/
figures/
models/        # 只有端到端用
```

## 文件

- `common.py`：读数据、分句、BM25 和 IDF
- `graph.py`：建段落图（实体、标题互引、TF-IDF）
- `selectors.py`：BM25、TF-IDF、MMR、Graph-BM25 和 IG-Graph
- `metrics.py`：各项评测指标
- `tune_selector.py`：在 150 道开发题上调参
- `eval_selectors.py`：在 350 道留出题上评测
- `bootstrap_ci.py`、`e2e_ci.py`：配对 bootstrap 区间
- `graph_stats.py`：图规模统计
- `review_checks.py`：论文里几项补充检查
- `run_e2e.py`、`onnx_reader.py`：端到端打包和 ONNX 阅读器
- `fig_selector.py`：画图 3～5

## 运行

```
python code/tune_selector.py
python code/eval_selectors.py
python code/bootstrap_ci.py
python code/e2e_ci.py
python code/fig_selector.py
python code/review_checks.py
```

`results/` 里带了这次运行的逐题结果，复算区间和画图不需要重新推理：`bootstrap_ci.py`、`e2e_ci.py`、`fig_selector.py` 直接读 `results/`；`review_checks.py` 还要数据文件。`tune_selector.py` 和 `eval_selectors.py` 需要先放好数据。

## 端到端

```
python code/run_e2e.py --model bert --budget 224 --k 3
python code/run_e2e.py --model distil2 --budget 224 --k 3
```

没有模型权重时可以只检查打包和 AIC/SIC：

```
python code/run_e2e.py --model bert --budget 224 --k 3 --dry-run
```

权重放在：

```
models/bert-squad2-onnx/model_quantized.onnx + vocab.txt
models/distilbert-squad2b-onnx/model_quantized.onnx + vocab.txt
```

两个模型的来源见根目录 README。脚本按 `(strategy, qid)` 保存进度，断了重跑不会覆盖已有记录。

## 几点约定

- 抽样种子 20261203，500 题里前 150 调参、后 350 留出
- 区间是按题配对重抽 4000 次
- 冗余率 `1 - |∪T_t| / Σ|T_t|`；段落召回两段各算 0.5