# 数据、模型、代码与文献来源

本文只列“实际进入实验管线”的资源；仅在相关工作里被引用、未进入管线的文献，在第 5 节单列。

## 1. 数据

| 项 | 内容 |
|---|---|
| 数据集 | HotpotQA（distractor 设定，dev split） |
| 官方页面 | https://hotpotqa.github.io/ ；代码与下载 https://github.com/hotpotqa/hotpot |
| 论文 | Yang Z, Qi P, Zhang S, et al. HotpotQA: A dataset for diverse, explainable multi-hop question answering[C]//EMNLP 2018. arXiv:1809.09600 |
| 本地文件 | `data/hotpot_dev_distractor_v1.parquet`（官方 dev 的 parquet 转换版，全量 7405 题） |
| 字段 | `id`、`question`、`answer`、`type`、`level`、`context`（10 段，每段含标题与句子）、`supporting_facts`（标题与句号） |
| 抽样 | 固定种子 20261203，`random.sample(data, 500)`；前 150 题调参，后 350 题留出 |
| 许可 | CC BY-SA 4.0（按官方发布） |
| 说明 | 字段按原发布读取，仅做空白清理，未补标；金标只在评测时使用，不进入图与任何策略的输入 |

## 2. 阅读器模型（仅第 5.5 节端到端）

| 角色 | checkpoint | 来源 | 用法 |
|---|---|---|---|
| 主抽取式阅读器 | `onnx-community/bert-base-uncased-squad2-ONNX`（量化 ONNX，约 110M 参数） | https://huggingface.co/onnx-community/bert-base-uncased-squad2-ONNX | 每段按句展开，首次适配（first-fit）打包到 224 词；ONNX Runtime 推理 |
| 第二抽取式阅读器 | `twmkn9/distilbert-base-uncased-squad2`（float32 ONNX，66M） | https://huggingface.co/twmkn9/distilbert-base-uncased-squad2 | 同一打包输入，作匹配对照 |

两个权重都是公开的 SQuAD 2.0 微调模型，本文未重新训练；分词与推理见 `code/onnx_reader.py`（自带 WordPiece，不依赖 transformers 与 PyTorch）。模型文件体积较大，未随包分发，放置路径见 `code/README.md`。

## 3. 代码与算法

| 模块 | 实现内容 | 是否自写 |
|---|---|---|
| `code/common.py` | parquet 读取、句级切分、BM25 与 IDF 统计 | 自写 |
| `code/graph.py` | 实体 IDF 加权 Jaccard（0.45）、标题互引（0.35）、TF-IDF 余弦（0.20）三项建边；个性化 PageRank（α=0.6，15 次迭代） | 自写 |
| `code/selectors.py` | BM25、TF-IDF、BM25+MMR、Graph-BM25、IG-Graph 五种策略，三种消融、两组强制权重与仅 IG 配置 | 自写 |
| `code/metrics.py` | 段落与句召回、冗余率、词数、答案可得性 | 自写 |
| `code/onnx_reader.py` | WordPiece 分词与 ONNX SQuAD2 阅读器 | 自写 |
| `code/eval_selectors.py` | 500 题抽样、11 种变体 × K∈{3,5} 的逐题评测 | 自写 |
| `code/tune_selector.py` | 150 题上的调参网格，输出 `results/ig_tune_log.json` 与 `best_params_ig.json`（不评估留出集；IDF、实体与图在 500 题上统计，不含金标） | 自写 |
| `code/run_e2e.py` | 四种策略的端到端打包与阅读器评测（350 题 × 4 策略）；`--dry-run` 在无权重时复算 AIC/SIC 供核对 | 自写 |
| `code/bootstrap_ci.py`、`code/e2e_ci.py` | 按题配对 bootstrap（4000 次，含 bridge/comparison 分解）与端到端 F1/EM 区间（IG-Graph、Graph-BM25 对 BM25，以及 IG-Graph 对 Graph-BM25） | 自写 |
| `code/graph_stats.py` | 局部图的边数、密度与度数统计（第 4.2 节），输出 `results/graph_stats.json` | 自写 |
| `code/review_checks.py` | 池内概率、条件入选率与存活率的分解，候选表覆盖、选中集合构成与完整证据召回，端到端四组补齐分解与贡献，AIC–F1 交叉，差值之差与 $\beta$ 敏感性 | 自写 |
| `code/fig_selector.py` | 图 3、图 4 与图 5（matplotlib） | 自写 |

算法来源：BM25 的评分形式与参数含义见 Robertson & Zaragoza（第 5 节 [6]，实现取 k1=1.2、b=0.75）；MMR 的贪心去冗余见 Carbonell & Goldstein [7]；子模最大化的 1−1/e 近似见 Nemhauser 等 [5]；条件互信息按 Shannon [3] 的经典定义实现（`selectors.py`）；个性化 PageRank 采用 Page 等 1999 年的标准定义：Page L, Brin S, Motwani R, Winograd T. The PageRank citation ranking: Bringing order to the web[R]. Stanford InfoLab, 1999（实现见 `graph.py`）。

## 4. 软件与排版

| 项 | 版本 / 说明 |
|---|---|
| Python | 3.9.11 |
| 依赖 | numpy、pyarrow、scipy、matplotlib、onnxruntime（见 `requirements.txt`） |
| 排版 | TeX Live 2026，XeLaTeX + `ctex`；`SHUreport.sty` 为按上海大学课程论文模板复刻的本地版式文件（封面、目录、页眉、标题间距、页码） |
| 模板参考 | Overleaf 模板“上海大学课程论文模板”，作者 Sheng Li，CC BY 4.0：https://www.overleaf.com/latex/templates/shang-hai-da-xue-ke-cheng-lun-wen-mo-ban/cdjvxnynrgzh |
| 图 1、图 2 | 正文 TikZ 示意图，无外部素材 |
| 图 3、图 4、图 5 | `figures/fig_main_cn.png`、`figures/fig_ablation_cn.png`、`figures/fig_e2e_cn.png`，由 `code/fig_selector.py` 生成（图 3 读 `results/results_ig.json`，图 4 的差值与区间与 `results/bootstrap_ci.json` 对应，图 5 读 `results/e2e_ci.json` 与 `results/selector_e2e_bert_b224.jsonl`），matplotlib 绘制，无外部素材 |
| 封面标识 | 上海大学校名标识，仅用于课程论文封面，不作他用 |

## 5. 参考文献（7 条，序号与正文首次引用顺序一致）

| 序号 | 文献 | 正文位置 |
|---|---|---|
| [1] | Lewis P, Perez E, Piktus A, et al. Retrieval-augmented generation for knowledge-intensive NLP tasks[C]//NeurIPS. 2020. | 第 1 节 |
| [2] | Yang Z, Qi P, Zhang S, et al. HotpotQA: A dataset for diverse, explainable multi-hop question answering[C]//EMNLP. 2018: 2369-2380. arXiv:1809.09600 | 第 1 节 |
| [3] | Shannon C E. A mathematical theory of communication[J]. Bell System Technical Journal, 1948, 27(3): 379-423. | 第 2.1 节 |
| [4] | Edge D, Trinh H, Cheng N, et al. From local to global: A graph RAG approach to query-focused summarization[EB/OL]. arXiv:2404.16130, 2024. | 第 3 节 |
| [5] | Nemhauser G L, Wolsey L A, Fisher M L. An analysis of approximations for maximizing submodular set functions—I[J]. Mathematical Programming, 1978, 14: 265-294. | 第 3 节 |
| [6] | Robertson S, Zaragoza H. The probabilistic relevance framework: BM25 and beyond[J]. FnTIR, 2009, 3(4): 333-389. | 第 3 节 |
| [7] | Carbonell J, Goldstein J. The use of MMR, diversity-based reranking for reordering documents and producing summaries[C]//SIGIR. 1998: 335-336. | 第 3 节 |

正文只列直接借用的方法、数据与模型；其余标准定义（条件互信息、PageRank）与工具链见第 3 节，不在文后另列条目。
