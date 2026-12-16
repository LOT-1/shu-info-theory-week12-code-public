# -*- coding: utf-8 -*-
"""复算论文中的诊断数字，结果写到 results/review_checks.json。"""
import collections
import json
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load_questions, CorpusStats
from graph import build_graphs
from selectors import select_graph_cover, GraphCoverSelector
from metrics import norm_answer, answer_contains, para_recall

DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
RES = os.path.join(ROOT, "results")
BEST = json.load(open(os.path.join(RES, "best_params.json"), encoding="utf-8"))
SEED = 20261203

data = load_questions(DATA)
random.seed(SEED)
sub = random.sample(data, 500)
test = sub[150:]
by_id = {q["id"]: q for q in test}
stats = CorpusStats(sub)
graphs = build_graphs(sub, stats)
rows = json.load(open(os.path.join(RES, "selector_rows.json"), encoding="utf-8"))
out = {}


def mean_of(strategy, K, key):
    v = [r[key] for r in rows if r["strategy"] == strategy and r["K"] == K]
    return statistics.mean(v)


# ---------------- A) 答案池、选中段落、打包句子三个环节 ----------------
P = statistics.mean(
    1.0 if any(answer_contains(p["text"], q["answer"]) for p in q["paras"]) else 0.0
    for q in test
)
print("P(answer in 10-paragraph pool) = %.3f" % P)
out["P"] = P

e2e = [json.loads(l) for l in open(os.path.join(RES, "selector_e2e_bert_b224.jsonl"), encoding="utf-8")]
aic = collections.defaultdict(list)
for r in e2e:
    aic[r["strategy"]].append(r["aic"])

# 注意：以下比值仅作描述，不是嵌套事件的条件概率链。
out["stages"] = {}
for s in ("BM25", "Graph-BM25", "Graph-Cover"):
    acc = mean_of(s, 3, "AnswerAcc")
    a = statistics.mean(aic[s])
    print("%-11s paragraph AnswerAcc=%.3f  packed-sentence AIC=%.3f  ratio vs P=%.3f"
          % (s, acc, a, acc / P))
    out["stages"][s] = {"AnswerAcc": acc, "AIC": a, "AnswerAcc_over_P": acc / P,
                        "AIC_over_P": a / P}

# ---------------- B) 选中集合构成与候选覆盖 ----------------
print("\nselected-set composition (K=3)")
out["composition"] = {}
for s in ("BM25", "Graph-Cover", "Seed+dh"):
    sel = [r for r in rows if r["strategy"] == s and r["K"] == 3]
    gold = restate = other = tot = 0
    for r in sel:
        q = by_id[r["qid"]]
        g = {x for x, _ in q["sf"]}
        tm = {p["title"]: p["text"] for p in q["paras"]}
        for t in r["selected"]:
            tot += 1
            if t in g:
                gold += 1
            elif answer_contains(tm.get(t, ""), q["answer"]):
                restate += 1
            else:
                other += 1
    print("%-10s gold=%.3f  restate-only=%.3f  other=%.3f (n=%d)"
          % (s, gold / tot, restate / tot, other / tot, tot))
    out["composition"][s] = {"gold": gold / tot, "restate": restate / tot,
                             "other": other / tot, "n": tot}

cov = n_nonempty = n_empty = 0
ncand = []
for q in test:
    sel = GraphCoverSelector(q, graphs[q["id"]], stats, BEST)
    if not sel.all_cands:
        n_empty += 1
        continue
    n_nonempty += 1
    ncand.append(len(sel.all_cands))
    if any(norm_answer(c) == norm_answer(q["answer"]) for c in sel.all_cands):
        cov += 1
n_total = len(test)
print("candidate table contains gold answer: %d/%d non-empty = %.3f; %d/%d all = %.3f; empty=%d; mean |cands|=%.1f"
      % (cov, n_nonempty, cov / n_nonempty, cov, n_total, cov / n_total, n_empty,
         statistics.mean(ncand)))
out["cand_cov"] = {
    "covered": cov, "n_nonempty": n_nonempty, "n_empty": n_empty, "n_total": n_total,
    "rate_nonempty": cov / n_nonempty, "rate_all": cov / n_total,
    "mean_size_nonempty": statistics.mean(ncand),
}

# B2) 完整证据召回：全部金标段落标题同时入选
out["all_recall"] = {}
for s in sorted(set(r["strategy"] for r in rows)):
    for K in (3, 5):
        vals = []
        for r in rows:
            if r["strategy"] != s or r["K"] != K:
                continue
            gold = set(t for t, _ in by_id[r["qid"]]["sf"])
            vals.append(1.0 if gold.issubset(set(r["selected"])) else 0.0)
        if vals:
            out["all_recall"]["%s@%d" % (s, K)] = statistics.mean(vals)
            print("all-recall %-22s K=%d %.3f (n=%d)" % (s, K, statistics.mean(vals), len(vals)))

# B3) 完整证据召回的配对区间（Graph-Cover - BM25, K=3）
def allrec_map(strategy, K):
    return {r["qid"]: 1.0 if set(t for t, _ in by_id[r["qid"]]["sf"]).issubset(set(r["selected"])) else 0.0
            for r in rows if r["strategy"] == strategy and r["K"] == K}
a, b = allrec_map("Graph-Cover", 3), allrec_map("BM25", 3)
qids = sorted(set(a) & set(b))
d = np.array([a[q] - b[q] for q in qids], dtype=float)
rng = np.random.default_rng(SEED)
boot = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5])
out["all_recall_ci"] = {"a": "Graph-Cover", "b": "BM25", "K": 3, "metric": "AllRecall",
                        "diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
                        "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum()),
                        "n": len(d)}
print("all-recall Graph-Cover - BM25 @3: %+.3f [%+.3f, %+.3f] W/L=%d/%d"
      % (d.mean(), lo, hi, (d > 1e-12).sum(), (d < -1e-12).sum()))

# ---------------- C) 端到端：支持段覆盖率分组与大片段句覆盖 ----------------
print("\ne2e split by support-paragraph coverage (SIC)")
by = collections.defaultdict(dict)
for r in e2e:
    by[r["strategy"]][r["qid"]] = r
b, g = by["BM25"], by["Graph-Cover"]
qids = sorted(set(b) & set(g))
common = [q for q in qids if b[q]["sic"] == 1.0 and g[q]["sic"] == 1.0]
new = [q for q in qids if b[q]["sic"] == 0.0 and g[q]["sic"] == 1.0]
lost = [q for q in qids if b[q]["sic"] == 1.0 and g[q]["sic"] == 0.0]
both0 = [q for q in qids if b[q]["sic"] < 1.0 and g[q]["sic"] < 1.0]
print("BM25 SIC=1 %d | Graph-Cover SIC=1 %d | common %d | new %d | lost %d | both0 %d"
      % (sum(1 for q in qids if b[q]["sic"] == 1), sum(1 for q in qids if g[q]["sic"] == 1),
         len(common), len(new), len(lost), len(both0)))
out["e2e_split"] = {}
for name, ss in (("common", common), ("new", new), ("lost", lost), ("both0", both0)):
    fb = statistics.mean(b[q]["f1"] for q in ss) if ss else 0.0
    fg = statistics.mean(g[q]["f1"] for q in ss) if ss else 0.0
    share = len(ss) * (fg - fb) / len(qids)
    print("%-7s n=%3d  BM25=%.3f  GC=%.3f  diff=%+.3f  contribution=%+.3f"
          % (name, len(ss), fb, fg, fg - fb, share))
    out["e2e_split"][name] = {"n": len(ss), "bm25_f1": fb, "gc_f1": fg,
                              "diff": fg - fb, "contribution": share}

# SIC=1 但金标句覆盖不足 1 的记录数
for s in ("BM25", "Graph-Cover"):
    rr = [r for r in e2e if r["strategy"] == s]
    z = sum(1 for r in rr if r["sic"] == 1 and r["gold_sent_cov"] < 1.0 - 1e-9)
    print("%-11s SIC=1 but gold-sentence coverage<1: %d/%d" % (s, z, len(rr)))
    out.setdefault("sic_sent_shortfall", {})[s] = {"n": z, "total": len(rr)}

# AIC 与 F1 的交叉
out["aic_f1"] = {}
for s in ("BM25", "Graph-Cover"):
    rr = [r for r in e2e if r["strategy"] == s]
    a1 = [r for r in rr if r["aic"] >= 1.0]
    a0 = [r for r in rr if r["aic"] < 1.0]
    z = sum(1 for r in a1 if r["f1"] == 0)
    pos = sum(1 for r in a0 if r["f1"] > 0)
    print("%-11s AIC=1 n=%d, F1=0 n=%d (%.2f); AIC<1 n=%d, F1>0 n=%d"
          % (s, len(a1), z, z / len(a1), len(a0), pos))
    out["aic_f1"][s] = {"n": len(rr), "aic1_n": len(a1), "aic1_f1zero": z,
                        "aic1_f1zero_rate": z / len(a1), "aic0_n": len(a0),
                        "aic0_f1pos": pos}

# ---------------- D) 差值之差 ----------------
def rec(strategy, K, t):
    return {r["qid"]: r["Recall"] for r in rows
            if r["strategy"] == strategy and r["K"] == K and r["type"] == t}
A_b, B_b = rec("Graph-Cover", 3, "bridge"), rec("Graph-Cover w/o q-entity", 3, "bridge")
A_c, B_c = rec("Graph-Cover", 3, "comparison"), rec("Graph-Cover w/o q-entity", 3, "comparison")
qb, qc = sorted(A_b), sorted(A_c)
db = np.array([A_b[q] - B_b[q] for q in qb])
dc = np.array([A_c[q] - B_c[q] for q in qc])
rng = np.random.default_rng(SEED)
dd = [dc[rng.integers(0, len(dc), len(dc))].mean() - db[rng.integers(0, len(db), len(db))].mean()
      for _ in range(4000)]
lo, hi = np.percentile(dd, [2.5, 97.5])
print("\ndiff-in-diff (qt, comparison - bridge) = %+.3f [%+.3f, %+.3f]"
      % (dc.mean() - db.mean(), lo, hi))
out["did_qt"] = {"diff": float(dc.mean() - db.mean()), "lo": float(lo), "hi": float(hi)}

# ---------------- E) 后验证据强度 beta 的敏感性 ----------------
print("\nbeta sensitivity (Graph-Cover, K=3 recall)")
out["beta"] = {}
for beta in (1.0, 2.5, 5.0):
    p = dict(BEST, beta=beta)
    vals = [para_recall(select_graph_cover(q, graphs[q["id"]], stats, 3, p), q) for q in test]
    print("  beta=%.1f  recall=%.3f" % (beta, statistics.mean(vals)))
    out["beta"][str(beta)] = statistics.mean(vals)

json.dump(out, open(os.path.join(RES, "review_checks.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nsaved results/review_checks.json")