# 代码说明

Python 3.9。依赖版本见根目录 `requirements.txt`；端到端推理另外需要 `onnxruntime`。

代码默认从 `code/` 的上一级找文件：

```
data/hotpot_dev_distractor_v1.parquet
results/
figures/
models/        # 只有端到端推理用
```

## 文件

- `common.py`：读数据、分句、BM25 和 IDF
- `graph.py`：建段落图（实体、标题互引、TF-IDF）
- `selectors.py`：BM25、TF-IDF、MMR、Graph-BM25 与 Graph-Cover（含可选的启发式后验熵降项）
- `metrics.py`：召回、冗余、答案匹配等评测指标
- `prepare_data.py`：把 HotpotQA 官方 JSON 转成项目用的 Parquet
- `tune_selector.py`：在 150 道开发题上调参
- `eval_selectors.py`：在 350 道留出题上评测
- `bootstrap_ci.py`、`e2e_ci.py`：配对 bootstrap 区间
- `graph_stats.py`：图规模统计
- `stats_sensitivity.py`：只用开发题统计量时的敏感性对照
- `review_checks.py`：候选覆盖、阶段指标、分组拆分等补充检查
- `wordpiece.py`、`vocab_uncased.txt`：基础 WordPiece 与本项目使用的 uncased 词表
- `run_e2e.py`、`onnx_reader.py`：端到端打包和 ONNX 阅读器
- `audit_reader_inputs.py`：按公开词表重建阅读器输入，复核 AIC、支持段覆盖率与截断
- `fig_main.py`、`fig_ablation.py`、`fig_e2e.py`：画论文里的三张结果图

## 运行

```
python code/tune_selector.py
python code/eval_selectors.py
python code/graph_stats.py
python code/bootstrap_ci.py
python code/stats_sensitivity.py
python code/e2e_ci.py
python code/review_checks.py
python code/audit_reader_inputs.py
python code/fig_main.py
python code/fig_ablation.py
python code/fig_e2e.py
```

`results/` 里带了本次运行的逐题结果和审计结果，复算区间与画图不需要重新推理；`tune_selector.py`、`eval_selectors.py`、`graph_stats.py`、`stats_sensitivity.py`、`review_checks.py` 需要先放好数据。

## 端到端

```
python code/run_e2e.py --model bert --budget 224 --k 3 --output-dir results/rerun_bert
python code/run_e2e.py --model distil2 --budget 224 --k 3 --output-dir results/rerun_distil
```

输出目录可以单独指定，重新跑时建议用空目录或加 `--overwrite`，避免断点续跑读到旧记录。没有模型权重时可以只检查打包和预截断诊断：

```
python code/run_e2e.py --model bert --budget 224 --k 3 --dry-run
```

权重放在：

```
models/bert-squad2-onnx/model_quantized.onnx + vocab.txt
models/distilbert-squad2b-onnx/model.onnx + vocab.txt
```

模型来源与 revision 见根目录 README。脚本按 `(strategy, qid)` 保存进度。

当前 `results/selector_e2e_*.jsonl` 是封存预测：仓库不含 ONNX 权重，没有重跑阅读器；`audit_reader_inputs.py` 用公开词表重建了实际输入，按 384 WordPiece 截断后的可见句子重算了 `aic`、`sic`、`gold_sent_cov` 等诊断字段，并保留预测与 F1/EM。预算只计句子正文词数，标题在拼接时按句重复加入且未计入 224 词预算，这一点在论文第 4.5 与 5.5 节有说明。

## 几点约定

- 抽样种子 20261203，500 题里前 150 调参、后 350 留出；题号清单在 `results/split_qids.json`
- 区间是按题配对重抽 4000 次
- 冗余率 `1 - |∪T_t| / Σ|T_t|`，其中 `T_t` 是每段内容词的集合；段落召回两段各算 0.5
- 答案匹配统一走 `metrics.answer_contains`：小写化、去标点与冠词、压缩空白，再按词边界匹配
- `sic` 字段是支持段覆盖率，只要求每个金标段至少有一句进入输入，不等于句子级全覆盖；另看 `gold_sent_cov`