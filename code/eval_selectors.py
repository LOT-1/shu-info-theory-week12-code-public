"""在 350 道留出题上评测各策略、组件消融和不同熵降权重（图检索侧固定取前 K 段）。"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import json
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_questions, CorpusStats
from graph import build_graphs
from selectors import (
    select_bm25,
    select_tfidf,
    select_mmr,
    select_graph_bm25,
    select_graph_cover,
)
from metrics import para_recall, sentence_recall, redundancy, token_cost, answer_paragraph_recall

DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
RES = os.path.join(ROOT, "results")
BEST = json.load(open(os.path.join(RES, "best_params.json"), encoding="utf-8"))
SEED = 20261203


def all_recall(selected, q):
    gold = sorted({t for t, _ in q["sf"]})
    return 1.0 if gold and set(gold).issubset(set(selected)) else 0.0


def main():
    data = load_questions(DATA)
    random.seed(SEED)
    sub = random.sample(data, 500)
    stats = CorpusStats(sub)
    graphs = build_graphs(sub, stats)
    test = sub[150:]

    variants = {
        "BM25": lambda q, g: select_bm25(q, stats, 5),
        "TF-IDF": lambda q, g: select_tfidf(q, stats, 5),
        "BM25+MMR": lambda q, g: select_mmr(q, stats, 5),
        "Graph-BM25": lambda q, g: select_graph_bm25(q, g, stats, 5),
        "Graph-Cover": lambda q, g: select_graph_cover(q, g, stats, 5, BEST),
        "Graph-Cover+dh.10": lambda q, g: select_graph_cover(q, g, stats, 5, dict(BEST, w_dh=0.10)),
        "Graph-Cover+dh.35": lambda q, g: select_graph_cover(q, g, stats, 5, dict(BEST, w_dh=0.35)),
        "Graph-Cover w/o graph": lambda q, g: select_graph_cover(q, g, stats, 5, dict(BEST, w_graph=0.0)),
        "Graph-Cover w/o novelty": lambda q, g: select_graph_cover(q, g, stats, 5, dict(BEST, w_nov=0.0)),
        "Graph-Cover w/o q-entity": lambda q, g: select_graph_cover(q, g, stats, 5, dict(BEST, w_qt=0.0)),
        "Seed+dh": lambda q, g: select_graph_cover(q, g, stats, 5,
                                                   dict(BEST, w_dh=1.0, w_rel=0.0, w_nov=0.0,
                                                        w_graph=0.0, w_qt=0.0)),
    }

    rows = {}
    selector_rows = []
    for name, fn in variants.items():
        recs = []
        for q in test:
            sel = fn(q, graphs[q["id"]])
            for K in (3, 5):
                s = sel[:K]
                row = {
                    "qid": q["id"], "K": K, "type": q["type"],
                    "Recall": para_recall(s, q),
                    "AllRecall": all_recall(s, q),
                    "SentRecall": sentence_recall(s, q),
                    "Redundancy": redundancy(s, q),
                    "Tokens": token_cost(s, q),
                    "AnswerAcc": answer_paragraph_recall(s, q),
                }
                recs.append(row)
                selector_rows.append(dict(row, strategy=name, selected=list(s)))
        rows[name] = {}
        for K in (3, 5):
            rk = [r for r in recs if r["K"] == K]
            rows[name][K] = {m: statistics.mean(r[m] for r in rk)
                             for m in ("Recall", "AllRecall", "SentRecall", "Redundancy", "Tokens", "AnswerAcc")}
            for t in ("bridge", "comparison"):
                rt = [r for r in rk if r["type"] == t]
                rows[name][K]["Recall:" + t] = statistics.mean(r["Recall"] for r in rt)
            rows[name][K]["Recall/1kTok"] = rows[name][K]["Recall"] / (rows[name][K]["Tokens"] / 1000)

    print("%-20s %2s %6s %6s %6s %7s %6s" % ("strategy", "K", "Recall", "AllR", "Red", "Tokens", "AnsAcc"))
    for name in variants:
        for K in (3, 5):
            r = rows[name][K]
            print("%-20s %2d %6.3f %6.3f %6.3f %7.1f %6.3f"
                  % (name, K, r["Recall"], r["AllRecall"], r["Redundancy"], r["Tokens"], r["AnswerAcc"]))

    with open(os.path.join(RES, "results.json"), "w", encoding="utf-8") as f:
        json.dump({name: {str(K): rows[name][K] for K in rows[name]} for name in rows}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(RES, "selector_rows.json"), "w", encoding="utf-8") as f:
        json.dump(selector_rows, f, ensure_ascii=False)


if __name__ == "__main__":
    main()