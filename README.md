# 单段后验熵降的局限：Graph-RAG 证据检索与诊断

上海大学未来技术学院 郑宜桥（25121628）

第 12 周综合课题

论文和代码都放在这个仓库里。实验在 HotpotQA 干扰段设定的固定候选池上比较了几种段落选择方法，主要看单段后验熵降为什么没有在多跳问答里带来稳定提升。

## 文件

- `main.pdf`：论文定稿
- `main.tex`、`SHUreport.sty`：LaTeX 源码和课程论文模板
- `code/`：实验代码，说明见 `code/README.md`
- `results/`：逐题结果、区间、输入侧复核和敏感性检查
- `figures/`：论文里的结果图（图 1、图 2 直接在 tex 里画）

## 怎么跑

用 Python 3.9：

```
pip install -r requirements.txt
python code/prepare_data.py --input data/hotpot_dev_distractor_v1.json --output data/hotpot_dev_distractor_v1.parquet
python code/tune_selector.py
python code/eval_selectors.py
python code/bootstrap_ci.py
python code/stats_sensitivity.py
python code/e2e_ci.py
python code/review_checks.py
python code/audit_reader_inputs.py
python code/fig_main.py
python code/fig_ablation.py
python code/fig_e2e.py
```

数据要自己下：把官方 HotpotQA dev distractor 的 `hotpot_dev_distractor_v1.json` 放到 `data/`，再用 `prepare_data.py` 转成 Parquet。本次实验使用的 Parquet SHA-256 是 `c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6`，抽样题号见 `results/split_qids.json`。`results/` 里已经放了本次运行的记录，所以只重画图或复核区间的话不用下数据，直接跑 `bootstrap_ci.py`、`e2e_ci.py`、`audit_reader_inputs.py` 和画图脚本即可（`review_checks.py` 与统计脚本仍需数据）。端到端实验还要放两个 ONNX 模型，路径写在 `code/README.md` 里；模型文件有点大，没有传上来。

350 道留出题上，Graph-Cover 三段段落召回是 0.817，同池 BM25 是 0.614；完整证据召回由 0.337 升到 0.671。不过调参后熵降项权重为 0，单独使用低于 BM25；收益主要来自图连接与题干覆盖，具体分析在论文里。

## 数据与模型

- 数据：HotpotQA（distractor，dev），CC BY-SA 4.0，https://hotpotqa.github.io/
- 阅读器：`onnx-community/bert-base-uncased-squad2-ONNX`（revision `f48ba2156677a06eed56b16137d9260419aca6a8`）和 `twmkn9/distilbert-base-uncased-squad2`（revision `84a8ab9f335a39297b69790f023f9e5ff70a3734`），都是公开的 SQuAD 2.0 模型，没有重新训练。仓库只保留了推理代码和两者共用的 uncased 词表（`code/vocab_uncased.txt`，SHA-256 `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3`），没有放权重文件。
- 模板：参考了 Overleaf 上的上海大学课程论文模板（作者 Sheng Li，CC BY 4.0）

编译论文用 XeLaTeX，跑三遍：

```
xelatex main.tex
xelatex main.tex
xelatex main.tex
```