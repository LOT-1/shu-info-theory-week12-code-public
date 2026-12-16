# -*- coding: utf-8 -*-
"""图的规模统计：每题 10 节点，阈值 0.02 后保留的边数与度数。"""
import os, sys, json, random, statistics
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_questions, CorpusStats
from graph import build_graphs

data = load_questions(os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet"))
random.seed(20261203)
sub = random.sample(data, 500)
stats = CorpusStats(sub)
gs = build_graphs(sub, stats)

edges = [len(g.weight) for g in gs.values()]
deg = []
dens = []
for g in gs.values():
    d = {t: len(g.neighbours(t)) for t in g.titles}
    deg.extend(d.values())
    dens.append(len(g.weight) / 45.0)
w = [v for g in gs.values() for v in g.weight.values()]
zero = sum(1 for e in edges if e == 0)

summary = {
    "n_questions": len(gs),
    "nodes_per_question": 10,
    "threshold": 0.02,
    "seed": 20261203,
    "edges_mean": round(statistics.mean(edges), 2),
    "edges_median": statistics.median(edges),
    "edges_min": min(edges),
    "edges_max": max(edges),
    "density_mean": round(statistics.mean(dens), 3),
    "degree_mean": round(statistics.mean(deg), 2),
    "degree_median": statistics.median(deg),
    "edge_weight_mean": round(statistics.mean(w), 3),
    "edge_weight_median": round(statistics.median(w), 3),
    "zero_edge_questions": zero,
    "zero_edge_rate": round(zero / len(edges), 4),
}

out = os.path.join(ROOT, "results", "graph_stats.json")
os.makedirs(os.path.dirname(out), exist_ok=True)
with open(out, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print("questions %d, nodes/question 10" % summary["n_questions"])
print("edges/question: mean %.1f  median %.0f  min %d  max %d" % (
    summary["edges_mean"], summary["edges_median"], summary["edges_min"], summary["edges_max"]))
print("density: mean %.3f" % summary["density_mean"])
print("degree: mean %.2f  median %.0f" % (summary["degree_mean"], summary["degree_median"]))
print("edge weight: mean %.3f  median %.3f" % (summary["edge_weight_mean"], summary["edge_weight_median"]))
print("questions with no edge: %d (%.1f%%)" % (zero, 100.0 * summary["zero_edge_rate"]))
print("written", out)