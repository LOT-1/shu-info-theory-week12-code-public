"""端到端 F1、EM、支持段覆盖率与 AIC 的配对 bootstrap 区间。"""

import json
import os
import sys

import numpy as np
try:
    sys.stdout.reconfigure(encoding="utf-8")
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
    return float(d.mean()), float(lo), float(hi), len(d)


def mean_metric(by, strategy, metric):
    return float(np.mean([r[metric] for r in by[strategy].values()]))


def main():
    out = []
    for reader, fname in FILES:
        by = load(fname)
        dF1, lo1, hi1, n = compare(by, "Graph-Cover", "BM25", "f1")
        dEM, lo2, hi2, _ = compare(by, "Graph-Cover", "BM25", "em")
        dG, log, hig, _ = compare(by, "Graph-BM25", "BM25", "f1")
        dS, los, his, _ = compare(by, "Graph-Cover", "Graph-BM25", "f1")
        dP, lop, hip, _ = compare(by, "Graph-Cover", "BM25", "sic")
        dC, loc, hic, _ = compare(by, "Graph-Cover", "BM25", "gold_sent_cov")
        dA, loa, hia, _ = compare(by, "Graph-Cover", "BM25", "aic")
        rec = {
            "reader": reader, "n": n,
            "f1_base": mean_metric(by, "BM25", "f1"),
            "f1_sel": mean_metric(by, "Graph-Cover", "f1"),
            "d_f1": dF1, "f1_lo": lo1, "f1_hi": hi1,
            "em_base": mean_metric(by, "BM25", "em"),
            "em_sel": mean_metric(by, "Graph-Cover", "em"),
            "d_em": dEM, "em_lo": lo2, "em_hi": hi2,
            "graph_f1": mean_metric(by, "Graph-BM25", "f1"),
            "graph_d_f1": dG, "graph_f1_lo": log, "graph_f1_hi": hig,
            "sel_vs_graph_d_f1": dS, "sel_vs_graph_lo": los, "sel_vs_graph_hi": his,
            "sic_base": mean_metric(by, "BM25", "sic"),
            "sic_sel": mean_metric(by, "Graph-Cover", "sic"),
            "d_sic": dP, "sic_lo": lop, "sic_hi": hip,
            "sent_cov_base": mean_metric(by, "BM25", "gold_sent_cov"),
            "sent_cov_sel": mean_metric(by, "Graph-Cover", "gold_sent_cov"),
            "d_sent_cov": dC, "sent_cov_lo": loc, "sent_cov_hi": hic,
            "aic_base": mean_metric(by, "BM25", "aic"),
            "aic_sel": mean_metric(by, "Graph-Cover", "aic"),
            "d_aic": dA, "aic_lo": loa, "aic_hi": hia,
            "tok_base": mean_metric(by, "BM25", "tokens_packed"),
            "tok_sel": mean_metric(by, "Graph-Cover", "tokens_packed"),
        }
        print("%-18s n=%d F1 %.3f->%.3f d=%+.3f [%+.3f,%+.3f] | EM %.3f->%.3f d=%+.3f [%+.3f,%+.3f] "
              "| Graph-BM25 d=%+.3f [%+.3f,%+.3f] | GC-GraphBM25 d=%+.3f [%+.3f,%+.3f] "
              "| support-para cov %.3f->%.3f | gold-sent cov %.3f->%.3f"
              % (rec["reader"], n, rec["f1_base"], rec["f1_sel"], rec["d_f1"], rec["f1_lo"], rec["f1_hi"],
                 rec["em_base"], rec["em_sel"], rec["d_em"], rec["em_lo"], rec["em_hi"],
                 rec["graph_d_f1"], rec["graph_f1_lo"], rec["graph_f1_hi"],
                 rec["sel_vs_graph_d_f1"], rec["sel_vs_graph_lo"], rec["sel_vs_graph_hi"],
                 rec["sic_base"], rec["sic_sel"], rec["sent_cov_base"], rec["sent_cov_sel"]))
        out.append(rec)
    with open(os.path.join(RES, "e2e_ci.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()