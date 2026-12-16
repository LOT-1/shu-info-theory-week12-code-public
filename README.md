# 单段信息增益的失效边界：Graph-RAG 节点选择的度量与诊断

上海大学未来技术学院 郑宜桥（学号 25121628）｜第 12 周综合课题

在同一候选池上比较 BM25、TF-IDF、BM25+MMR、Graph-BM25 与 IG-Graph，并分析单段信息增益在多跳问答中失效的原因。

## 文件

- `main.pdf`、`main.tex`：9 页课程论文与 LaTeX 源文件（摘要单独一页；目录、摘要用罗马页码 I、II，正文从第 1 页起）
- `SHUreport.sty`：课程论文版式文件
- `figures/`：图 3 同池对照总览、图 4 组件消融、图 5 端到端与诊断，以及封面校名标识（图 1、图 2 为正文 TikZ 示意图）
- `code/`：构图、选择器、评测、调参、bootstrap、端到端与绘图脚本，说明见 `code/README.md`
- `results/`：逐题记录、区间输出、调参日志与补充检查结果
- `SOURCES.md`：数据、模型、软件与文献来源
- `requirements.txt`：Python 依赖

## 主要结果（350 道留出题，同池 10 候选段）

| 策略 | 段落召回@3 | 段落召回@5 | 完整证据@3 | 冗余@3 | 词数@3 | 答案可得性@3 |
|---|---|---|---|---|---|---|
| BM25 | 0.614 | 0.723 | 0.337 | 0.291 | 215.4 | 0.531 |
| BM25+MMR | 0.627 | 0.727 | 0.337 | 0.271 | 220.0 | 0.560 |
| Graph-BM25 | 0.700 | 0.780 | 0.443 | 0.305 | 223.5 | 0.606 |
| IG-Graph | 0.817 | 0.887 | 0.671 | 0.282 | 228.6 | 0.717 |

配对 bootstrap（4000 次，按题重抽）显示，IG-Graph 相对 BM25 的段落召回 @3 提升为 +0.203 [+0.169, +0.237]（144 胜、18 负、188 平），@5 为 +0.164 [+0.136, +0.194]；完整证据召回 @3 为 0.671 对 0.337（差 +0.334 [+0.277, +0.391]）。端到端 F1 由 0.192 升到 0.248（BERT-SQuAD2）、0.198 升到 0.264（DistilBERT-SQuAD2）。

## 运行

Python 3.9，安装依赖：

```
python -m pip install -r requirements.txt
```

数据需自行准备：将 HotpotQA dev distractor 的 `hotpot_dev_distractor_v1.parquet` 放入 `data/`。端到端实验还需要两个 ONNX 阅读器权重，具体路径见 `code/README.md`；`results/` 已附本次运行的逐题记录，因此区间与汇总检查无需模型即可复算。

按顺序运行：

```
python code/tune_selector.py
python code/eval_selectors.py
python code/bootstrap_ci.py
python code/fig_selector.py
python code/e2e_ci.py
python code/review_checks.py
```

数据与模型来源、许可和字段说明见 `SOURCES.md`。代码使用 MIT 许可，见 `LICENSE`。

## 编译论文

```
xelatex main.tex
xelatex main.tex
```

需要 TeX Live 2020 及以上，包含 `ctex`、`xeCJK`、`titlesec` 与 `tikz`。