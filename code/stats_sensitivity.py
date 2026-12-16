# -*- coding: utf-8 -*-
"""敏感性对照：IDF/词先验只用 150 道开发题统计时，留出集结果是否稳定。"""
import json
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_questions, CorpusStats
from graph import build_graphs
from selectors import select_bm25, select_graph_bm25, select_graph_cover
from metrics import para_recall

DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
RES = os.path.join(ROOT, "results")
BEST = json.load(open(os.path.join(RES, "best_params.json"), encoding="utf-8"))
SEED = 20261203

data = load_questions(DATA)
random.seed(SEED)
sub = random.sample(data, 500)
dev, test = sub[:150], sub[150:]

out = {}
for name, stats_fit in (("all500", sub), ("dev150", dev)):
    stats = CorpusStats(stats_fit)
    graphs = build_graphs(sub, stats)
    r = {
        "BM25": statistics.mean(para_recall(select_bm25(q, stats, 5)[:3], q) for q in test),
        "Graph-BM25": statistics.mean(
            para_recall(select_graph_bm25(q, graphs[q["id"]], stats, 5)[:3], q) for q in test),
        "Graph-Cover": statistics.mean(
            para_recall(select_graph_cover(q, graphs[q["id"]], stats, 5, BEST)[:3], q) for q in test),
    }
    out[name] = r
    print(name, {k: round(v, 4) for k, v in r.items()})

out["diff_all500_minus_dev150"] = {
    k: out["all500"][k] - out["dev150"][k] for k in ("BM25", "Graph-BM25", "Graph-Cover")
}
print("diff", {k: round(v, 4) for k, v in out["diff_all500_minus_dev150"].items()})
with open(os.path.join(RES, "stats_sensitivity.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)