"""Paired bootstrap over the held-out 350 questions.

Reads ``results/selector_rows_ig.json`` (350 questions x 11 variants x K in
{3,5}) and reports, for every comparison used in the paper, the mean paired
difference and its 95% percentile interval (4000 resamples over question ids).

Run:  python code/bootstrap_ci.py
"""

import json
import os
import statistics

import sys

import numpy as np
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
N_BOOT = 4000
SEED = 20261203

PAIRS = [
    ("IG-Graph", "BM25", "3", "Recall"),
    ("IG-Graph", "BM25", "5", "Recall"),
    ("Graph-BM25", "BM25", "3", "Recall"),
    ("IG-Graph", "Graph-BM25", "3", "Recall"),
    ("BM25+MMR", "BM25", "3", "Recall"),
    ("IG only", "BM25", "3", "Recall"),
    ("IG-Graph", "BM25", "3", "AnswerAcc"),
    ("w/o graph", "IG-Graph", "3", "Recall"),
    ("w/o q-entity", "IG-Graph", "3", "Recall"),
    ("w/o novelty", "IG-Graph", "3", "Recall"),
    ("IG-Graph w_ig=.10", "IG-Graph", "3", "Recall"),
    ("IG-Graph w_ig=.35", "IG-Graph", "3", "Recall"),
    ("IG only", "IG-Graph", "3", "Recall"),
]


def load():
    with open(os.path.join(RES, "selector_rows_ig.json"), encoding="utf-8") as f:
        rows = json.load(f)
    table = {}
    for r in rows:
        table.setdefault((r["strategy"], str(r["K"])), {})[r["qid"]] = r
    return table


def paired(table, a, b, K, metric, only_type=None):
    A, B = table[(a, K)], table[(b, K)]
    qids = sorted(set(A) & set(B))
    if only_type is not None:
        qids = [q for q in qids if A[q]["type"] == only_type]
    d = np.array([A[q][metric] - B[q][metric] for q in qids], dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    return d.mean(), lo, hi, wins, losses, len(d)


def main():
    table = load()
    print("%-34s %7s  %-20s %10s" % ("comparison", "diff", "95% interval", "W/L"))
    out = []
    for a, b, K, metric in PAIRS:
        m, lo, hi, w, l, n = paired(table, a, b, K, metric)
        tag = "%s - %s @K=%s %s" % (a, b, K, metric)
        print("%-34s %+7.3f  [%+.3f, %+.3f]  %4d/%-4d n=%d"
              % (tag, m, lo, hi, w, l, n))
        out.append({"a": a, "b": b, "K": K, "metric": metric,
                    "diff": m, "lo": lo, "hi": hi,
                    "wins": w, "losses": l, "n": n})
    with open(os.path.join(RES, "bootstrap_ci.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)

    # by-question-type decomposition of the two component ablations (K=3)
    type_pairs = [
        ("IG-Graph", "w/o q-entity"),
        ("IG-Graph", "w/o graph"),
    ]
    print("\nby type (K=3, Recall): advantage of IG-Graph over the ablated variant")
    tout = []
    for a, b in type_pairs:
        for t in ("bridge", "comparison"):
            m, lo, hi, w, l, n = paired(table, a, b, "3", "Recall", only_type=t)
            print("%-28s %-11s %+7.3f  [%+.3f, %+.3f]  %3d/%-3d n=%d"
                  % ("%s - %s" % (a, b), t, m, lo, hi, w, l, n))
            tout.append({"a": a, "b": b, "K": "3", "metric": "Recall",
                         "type": t, "diff": m, "lo": lo, "hi": hi,
                         "wins": w, "losses": l, "n": n})
    with open(os.path.join(RES, "type_ci.json"), "w", encoding="utf-8") as f:
        json.dump(tout, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
