# 单段信息增益的失效边界：Graph-RAG 节点选择的度量与诊断

上海大学未来技术学院 郑宜桥（25121628）

第 12 周综合课题

论文和代码都放在这个仓库里。实验在 HotpotQA 的固定 10 段候选池上比较了几种段落选择方法，主要看单段信息增益为什么在多跳问答里不太好用。

## 文件

- `main.pdf`：论文定稿（9 页）
- `main.tex`、`SHUreport.sty`：LaTeX 源码和课程论文模板
- `code/`：实验代码，说明见 `code/README.md`
- `results/`：逐题结果、区间和补充检查
- `figures/`：论文里的三张结果图（图 1、图 2 直接在 tex 里画）

## 怎么跑

用 Python 3.9：

```
pip install -r requirements.txt
python code/tune_selector.py
python code/eval_selectors.py
python code/bootstrap_ci.py
python code/e2e_ci.py
python code/fig_selector.py
python code/review_checks.py
```

数据要自己下，把 HotpotQA dev distractor 的 `hotpot_dev_distractor_v1.parquet` 放到 `data/`。`results/` 里已经放了这次跑的记录，所以只重画图或复算区间的话不用下数据，直接跑 `bootstrap_ci.py`、`e2e_ci.py`、`fig_selector.py` 就行。端到端实验还要放两个 ONNX 模型，路径写在 `code/README.md` 里；模型有点大，没有传上来。

350 道留出题上，IG-Graph 三段段落召回是 0.817，同池 BM25 是 0.614；不过单独的信息增益项并没有带来提升，具体分析在论文里。

## 数据与模型

- 数据：HotpotQA（distractor，dev），CC BY-SA 4.0，https://hotpotqa.github.io/
- 阅读器：`onnx-community/bert-base-uncased-squad2-ONNX` 和 `twmkn9/distilbert-base-uncased-squad2`，都是公开的 SQuAD 2.0 模型，没有重新训练
- 模板：参考了 Overleaf 上的上海大学课程论文模板（作者 Sheng Li，CC BY 4.0）

编译论文用 XeLaTeX，跑两遍：

```
xelatex main.tex
xelatex main.tex
```