"""End-to-end reader comparison: paired bootstrap on F1 and EM.

Reads the two packed-context evaluations at budget 224 (BERT-SQuAD2 and
DistilBERT-SQuAD2, both ONNX int8 / float32 as noted in the paper) and reports
IG-Graph minus BM25 on the same 350 questions.

Run:  python code/e2e_ci.py
"""

import json
import os

import sys

import numpy as np
try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FILES = [
    ("BERT-SQuAD2", "selector_e2e_bert_b224.jsonl"),
    ("DistilBERT-SQuAD2", "selector_e2e_distil2_b224.jsonl"),
]
N_BOOT = 4000
SEED = 20261203


def load(name):
    rows = [json.loads(l) for l in open(os.path.join(RES, name), encoding="utf-8")]
    by = {}
    for r in rows:
        by.setdefault(r["strategy"], {})[r["qid"]] = r
    return by


def compare(by, a, b, metric):
    A, B = by[a], by[b]
    qids = sorted(set(A) & set(B))
    d = np.array([A[q][metric] - B[q][metric] for q in qids], dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(d), size=(N_BOOT, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return d.mean(), lo, hi, len(d)


def main():
    out = []
    for reader, fname in FILES:
        by = load(fname)
        f1_a = np.mean([r["f1"] for r in by["IG-Graph"].values()])
        f1_b = np.mean([r["f1"] for r in by["BM25"].values()])
        em_a = np.mean([r["em"] for r in by["IG-Graph"].values()])
        em_b = np.mean([r["em"] for r in by["BM25"].values()])
        dF1, lo1, hi1, n = compare(by, "IG-Graph", "BM25", "f1")
        dEM, lo2, hi2, _ = compare(by, "IG-Graph", "BM25", "em")
        f1_g = np.mean([r["f1"] for r in by["Graph-BM25"].values()])
        dG, log, hig, _ = compare(by, "Graph-BM25", "BM25", "f1")
        dS, los, his, _ = compare(by, "IG-Graph", "Graph-BM25", "f1")
        tok_a = np.mean([r["tokens_packed"] for r in by["IG-Graph"].values()])
        tok_b = np.mean([r["tokens_packed"] for r in by["BM25"].values()])
        print("%-19s n=%d  F1 %.3f->%.3f  d=%+.3f [%+.3f,%+.3f]  "
              "EM %.3f->%.3f  d=%+.3f [%+.3f,%+.3f]  "
              "Graph-BM25 %.3f d=%+.3f [%+.3f,%+.3f]  "
              "IG-Graph-Graph-BM25 d=%+.3f [%+.3f,%+.3f]  tokens %.1f->%.1f"
              % (reader, n, f1_b, f1_a, dF1, lo1, hi1,
                 em_b, em_a, dEM, lo2, hi2,
                 f1_g, dG, log, hig, dS, los, his, tok_b, tok_a))
        out.append({"reader": reader, "n": n,
                    "f1_base": f1_b, "f1_sel": f1_a, "d_f1": dF1,
                    "f1_lo": lo1, "f1_hi": hi1,
                    "em_base": em_b, "em_sel": em_a, "d_em": dEM,
                    "em_lo": lo2, "em_hi": hi2,
                    "graph_f1": f1_g, "graph_d_f1": dG,
                    "graph_f1_lo": log, "graph_f1_hi": hig,
                    "sel_vs_graph_d_f1": dS,
                    "sel_vs_graph_lo": los, "sel_vs_graph_hi": his,
                    "tok_base": tok_b, "tok_sel": tok_a})
    with open(os.path.join(RES, "e2e_ci.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
