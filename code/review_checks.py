# -*- coding: utf-8 -*-
"""正文中三类补充量的统一复算脚本（对应第 2.4、5.5、5.6 节）：

A) 答案串的池内概率 P、条件入选率 L、打包存活率 rho（第 2.4 / 5.6 节）
B) 选中集合构成、候选表覆盖率与完整证据召回（第 2.2 / 5.1 节）
C) 端到端增益的补齐分解（第 5.5 节）
D) 题干项在两类题型上的差值之差（第 5.1 节，正文未列数值，供复核）
E) beta 敏感性（第 6 节）

运行：python code/review_checks.py（约 3-5 分钟）
输出：results/review_checks.json
"""
import os, sys, json, statistics, collections, random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from common import load_questions, CorpusStats
from graph import build_graphs
from selectors import select_ig, InfoGainSelector
from metrics import para_recall, norm_answer

DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
RES = os.path.join(ROOT, "results")
BEST = json.load(open(os.path.join(RES, "best_params_ig.json"), encoding="utf-8"))
SEED = 20261203

data = load_questions(DATA)
random.seed(SEED)
sub = random.sample(data, 500)
test = sub[150:]
by_id = {q["id"]: q for q in test}
stats = CorpusStats(sub)
graphs = build_graphs(sub, stats)
rows = json.load(open(os.path.join(RES, "selector_rows_ig.json"), encoding="utf-8"))
out = {}

def mean_of(strategy, K, key):
    v = [r[key] for r in rows if r["strategy"] == strategy and r["K"] == K]
    return statistics.mean(v)

# ---------------- A) P, L, rho ----------------
def answer_in_pool(q):
    ans = norm_answer(q["answer"])
    if not ans:
        return 0.0
    return 1.0 if any(ans in norm_answer(p["text"]) for p in q["paras"]) else 0.0

P = statistics.mean(answer_in_pool(q) for q in test)
e2e = [json.loads(l) for l in open(os.path.join(RES, "selector_e2e_bert_b224.jsonl"), encoding="utf-8")]
aic, sic = collections.defaultdict(list), collections.defaultdict(list)
for r in e2e:
    aic[r["strategy"]].append(r["aic"])
    sic[r["strategy"]].append(r["sic"])

print("P(answer in 10-paragraph pool) = %.3f" % P)
out["P"] = P
out["decomp"] = {}
for s in ("BM25", "Graph-BM25", "IG-Graph"):
    acc = mean_of(s, 3, "AnswerAcc")
    a = statistics.mean(aic[s])
    L, rho = acc / P, a / acc
    print("%-11s AnswerAcc=%.3f  AICtx=%.3f  L=%.3f  rho=%.3f" % (s, acc, a, L, rho))
    out["decomp"][s] = {"AnswerAcc": acc, "AICtx": a, "L": L, "rho": rho}

# ---------------- B) 选中集合构成与候选覆盖 ----------------
print("\nselected-set composition (K=3)")
out["composition"] = {}
for s in ("BM25", "IG-Graph", "IG only"):
    sel = [r for r in rows if r["strategy"] == s and r["K"] == 3]
    gold = rep = tot = 0
    for r in sel:
        q = by_id[r["qid"]]
        g = {x for x, _ in q["sf"]}
        ans = norm_answer(q["answer"])
        tm = {p["title"]: norm_answer(p["text"]) for p in q["paras"]}
        for t in r["selected"]:
            tot += 1
            if t in g:
                gold += 1
            elif ans and ans in tm.get(t, ""):
                rep += 1
    print("%-9s gold=%.3f  restate-only=%.3f (n=%d)" % (s, gold / tot, rep / tot, tot))
    out["composition"][s] = {"gold": gold / tot, "restate": rep / tot, "n": tot}

cov = n = 0
ncand = []
for q in test:
    s = InfoGainSelector(q, graphs[q["id"]], stats, BEST)
    if not s.all_cands:
        continue
    n += 1
    ncand.append(len(s.all_cands))
    if any(norm_answer(c) == norm_answer(q["answer"]) for c in s.all_cands):
        cov += 1
print("candidate table contains gold answer: %.3f (n=%d), mean |cands|=%.1f"
      % (cov / n, n, statistics.mean(ncand)))
out["cand_cov"] = {"rate": cov / n, "n": n, "mean_size": statistics.mean(ncand)}

# B2) 完整证据召回：两段金标标题同时入选的题比例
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

# B3) 完整证据召回的配对区间（IG-Graph - BM25, K=3）
def allrec_map(strategy, K):
    return {r["qid"]: 1.0 if set(t for t, _ in by_id[r["qid"]]["sf"]).issubset(set(r["selected"])) else 0.0
            for r in rows if r["strategy"] == strategy and r["K"] == K}
a, b = allrec_map("IG-Graph", 3), allrec_map("BM25", 3)
qids = sorted(set(a) & set(b))
d = np.array([a[q] - b[q] for q in qids], dtype=float)
rng = np.random.default_rng(SEED)
boot = d[rng.integers(0, len(d), size=(4000, len(d)))].mean(axis=1)
lo, hi = np.percentile(boot, [2.5, 97.5])
out["all_recall_ci"] = {"a": "IG-Graph", "b": "BM25", "K": 3, "metric": "AllRecall",
                        "diff": float(d.mean()), "lo": float(lo), "hi": float(hi),
                        "wins": int((d > 1e-12).sum()), "losses": int((d < -1e-12).sum()),
                        "n": len(d)}
print("all-recall IG-Graph - BM25 @3: %+.3f [%+.3f, %+.3f] W/L=%d/%d"
      % (d.mean(), lo, hi, (d > 1e-12).sum(), (d < -1e-12).sum()))

# ---------------- C) 端到端补齐分解 ----------------
print("\ne2e decomposition by SIC group")
by = collections.defaultdict(dict)
for r in e2e:
    by[r["strategy"]][r["qid"]] = r
b, g = by["BM25"], by["IG-Graph"]
qids = sorted(set(b) & set(g))
common = [q for q in qids if b[q]["sic"] == 1.0 and g[q]["sic"] == 1.0]
new = [q for q in qids if b[q]["sic"] == 0.0 and g[q]["sic"] == 1.0]
lost = [q for q in qids if b[q]["sic"] == 1.0 and g[q]["sic"] == 0.0]
both0 = [q for q in qids if b[q]["sic"] < 1.0 and g[q]["sic"] < 1.0]
print("BM25 SIC=1 %d | IG SIC=1 %d | common %d | new %d | lost %d | both0 %d"
      % (sum(1 for q in qids if b[q]["sic"] == 1), sum(1 for q in qids if g[q]["sic"] == 1),
         len(common), len(new), len(lost), len(both0)))
out["e2e_split"] = {}
for name, ss in (("common", common), ("new", new), ("lost", lost), ("both0", both0)):
    fb = statistics.mean(b[q]["f1"] for q in ss)
    fg = statistics.mean(g[q]["f1"] for q in ss)
    share = len(ss) * (fg - fb) / len(qids)
    print("%-7s n=%3d  BM25=%.3f  IG=%.3f  diff=%+.3f  contribution=%+.3f"
          % (name, len(ss), fb, fg, fg - fb, share))
    out["e2e_split"][name] = {"n": len(ss), "bm25_f1": fb, "ig_f1": fg,
                              "diff": fg - fb, "contribution": share}

# AIC 与 F1 的交叉：答案可见是否充分 / 必要
out["aic_f1"] = {}
for s in ("BM25", "IG-Graph"):
    rr = [r for r in e2e if r["strategy"] == s]
    a1 = [r for r in rr if r["aic"] >= 1.0]
    a0 = [r for r in rr if r["aic"] < 1.0]
    z = sum(1 for r in a1 if r["f1"] == 0)
    pos = sum(1 for r in a0 if r["f1"] > 0)
    print("%-9s AIC=1 n=%d, F1=0 n=%d (%.2f); AIC<1 n=%d, F1>0 n=%d"
          % (s, len(a1), z, z / len(a1), len(a0), pos))
    out["aic_f1"][s] = {"n": len(rr), "aic1_n": len(a1), "aic1_f1zero": z,
                        "aic1_f1zero_rate": z / len(a1), "aic0_n": len(a0),
                        "aic0_f1pos": pos}

# ---------------- D) 差值之差 ----------------
def rec(strategy, K, t):
    return {r["qid"]: r["Recall"] for r in rows
            if r["strategy"] == strategy and r["K"] == K and r["type"] == t}
A_b, B_b = rec("IG-Graph", 3, "bridge"), rec("w/o q-entity", 3, "bridge")
A_c, B_c = rec("IG-Graph", 3, "comparison"), rec("w/o q-entity", 3, "comparison")
qb, qc = sorted(A_b), sorted(A_c)
db = np.array([A_b[q] - B_b[q] for q in qb])
dc = np.array([A_c[q] - B_c[q] for q in qc])
rng = np.random.default_rng(SEED)
d = [dc[rng.integers(0, len(dc), len(dc))].mean() - db[rng.integers(0, len(db), len(db))].mean()
     for _ in range(4000)]
lo, hi = np.percentile(d, [2.5, 97.5])
print("\ndiff-in-diff (qt, comparison - bridge) = %+.3f [%+.3f, %+.3f]"
      % (dc.mean() - db.mean(), lo, hi))
out["did_qt"] = {"diff": float(dc.mean() - db.mean()), "lo": float(lo), "hi": float(hi)}

# ---------------- E) beta 敏感性 ----------------
print("\nbeta sensitivity (IG-Graph, K=3 recall)")
out["beta"] = {}
for beta in (1.0, 2.5, 5.0):
    p = dict(BEST, beta=beta)
    vals = [para_recall(select_ig(q, graphs[q["id"]], stats, 3, p), q) for q in test]
    print("  beta=%.1f  recall=%.3f" % (beta, statistics.mean(vals)))
    out["beta"][str(beta)] = statistics.mean(vals)

json.dump(out, open(os.path.join(RES, "review_checks.json"), "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
print("\nsaved results/review_checks.json")