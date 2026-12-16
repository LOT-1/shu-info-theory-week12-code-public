"""Re-tune the information-gain selector with IG on a comparable scale.

The pilot grid fixed w_ig = 0.0, because the absolute entropy drop is O(0.01--0.1)
nats while the other terms live in [0, 1]; a linear weight on that scale can only
ever be near zero. Here the IG term is the *relative* entropy drop
(H_before - H_after) / H_before, which is also in [0, 1], and the grid is centred
on the incumbent weights so that the comparison isolates w_ig.

Protocol is unchanged: 500 HotpotQA dev questions sampled with seed 20261203,
first 150 dev for the grid, last 350 test held out. Corpus statistics and graphs
are built once on all 500 questions without gold labels (transductive); this
script does not evaluate the test split. The 350-question numbers come from
eval_selectors.py, run once after the grid is closed.
"""

import os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

import itertools
import json
import random
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_questions, CorpusStats
from graph import build_graphs
from selectors import select_ig
from metrics import para_recall, redundancy

DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
OUT = os.path.join(ROOT, "results", "best_params_ig.json")
LOG = os.path.join(ROOT, "results", "ig_tune_log.json")

BASE = {
    "w_ig": 0.0,
    "w_rel": 0.2,
    "w_nov": 0.25,
    "w_graph": 0.4,
    "w_qt": 0.4,
    "pool_m": 5,
    "edge_min": 0.25,
    "seed_graph": 0.3,
    "ig_norm": True,
}


def evaluate(params, qs, graphs, stats):
    r3, r5, red = [], [], []
    for q in qs:
        sel = select_ig(q, graphs[q["id"]], stats, 5, params)
        r3.append(para_recall(sel[:3], q))
        r5.append(para_recall(sel[:5], q))
        red.append(redundancy(sel[:3], q))
    return statistics.mean(r3), statistics.mean(r5), statistics.mean(red)


def main():
    t0 = time.time()
    data = load_questions(DATA)
    random.seed(20261203)
    sub = random.sample(data, 500)
    stats = CorpusStats(sub)
    graphs = build_graphs(sub, stats)
    dev = sub[:150]

    grid = []
    for w_ig in (0.0, 0.1, 0.2, 0.35, 0.5):
        for w_rel in (0.2, 0.35):
            for pool_m in (5, 10):
                p = dict(BASE, w_ig=w_ig, w_rel=w_rel, pool_m=pool_m)
                grid.append(p)

    log = []
    best = None
    for i, p in enumerate(grid, 1):
        r3, r5, red = evaluate(p, dev, graphs, stats)
        key = round(0.5 * r3 + 0.5 * r5, 4)
        log.append({"params": p, "dev_r3": round(r3, 4), "dev_r5": round(r5, 4),
                    "dev_red": round(red, 4)})
        print("%2d/%d w_ig=%.2f w_rel=%.2f pool=%d  R3=%.3f R5=%.3f red=%.3f  %.0fs"
              % (i, len(grid), p["w_ig"], p["w_rel"], p["pool_m"], r3, r5, red, time.time() - t0),
              flush=True)
        if best is None or (key, -red) > (best[0], -best[2]):
            best = (key, p, red)

    # refine around the winner: novelty and graph balance, same w_ig
    p0 = best[1]
    for w_nov, w_graph in itertools.product((0.15, 0.25, 0.35), (0.3, 0.4, 0.5)):
        if (w_nov, w_graph) == (p0["w_nov"], p0["w_graph"]):
            continue  # 与 20 组网格中的最优点重合，不重复评
        p = dict(p0, w_nov=w_nov, w_graph=w_graph)
        r3, r5, red = evaluate(p, dev, graphs, stats)
        key = round(0.5 * r3 + 0.5 * r5, 4)
        log.append({"params": p, "dev_r3": round(r3, 4), "dev_r5": round(r5, 4),
                    "dev_red": round(red, 4)})
        print("refine w_nov=%.2f w_graph=%.2f  R3=%.3f R5=%.3f red=%.3f" % (w_nov, w_graph, r3, r5, red),
              flush=True)
        if (key, -red) > (best[0], -best[2]):
            best = (key, p, red)

    p = best[1]
    print("BEST", json.dumps(p), flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(p, f, indent=2)
    with open(LOG, "w", encoding="utf-8") as f:
        json.dump({"grid": log, "best": p}, f, indent=2)


if __name__ == "__main__":
    main()

