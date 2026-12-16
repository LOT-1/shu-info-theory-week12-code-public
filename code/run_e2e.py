"""端到端实验：把选中的段落按词数预算打包，交给 ONNX 阅读器打分。

用法:
    python code/run_e2e.py --model bert --budget 224
    python code/run_e2e.py --model distil2 --budget 224
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from common import load_questions, tokenize
from metrics import answer_contains

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
MODELS = {
    "bert": "bert-squad2-onnx",
    "distil2": "distilbert-squad2b-onnx",
}
STRATEGIES = ("BM25", "BM25+MMR", "Graph-BM25", "Graph-Cover")


def has_answer(text, answer):
    """与段落级评测共用同一套归一化答案匹配。"""
    return answer_contains(text, answer)


def pack_selected(q, titles, budget):
    """把选中的段落展开成句子，按正文词数预算贪心打包。

    预算只约束句子正文；拼接上下文时每个句子前会加上所属段落标题，
    标题词数计入实际阅读器输入，但不占本预算。阅读器另有 384 WordPiece 上限。
    """
    by_title = {}
    for pid, para in enumerate(q["paras"]):
        by_title.setdefault(para["title"], pid)
    chosen = []
    used = 0
    for title in titles:
        pid = by_title.get(title)
        if pid is None:
            continue
        for sidx, sent in enumerate(q["paras"][pid]["sentences"]):
            n = len(tokenize(sent))
            if n == 0:
                continue
            if used + n > budget:
                continue
            chosen.append((pid, sidx, sent))
            used += n
    return chosen, used


def diagnostics(q, chosen):
    gold_paras = sorted({t for t, _ in q["sf"]})
    gold_sents = {(t, sid) for t, sid in q["sf"]}
    chosen_titles = {q["paras"][pid]["title"] for pid, _, _ in chosen}
    chosen_pairs = {(q["paras"][pid]["title"], sidx) for pid, sidx, _ in chosen}
    cov_para = len(chosen_titles & set(gold_paras)) / len(gold_paras)
    cov_sent = len(chosen_pairs & gold_sents) / len(gold_sents)
    aic = int(any(has_answer(s, q["answer"]) for _, _, s in chosen))
    ga_aic = int(any(
        has_answer(s, q["answer"])
        for pid, sidx, s in chosen
        if (q["paras"][pid]["title"], sidx) in gold_sents
    ))
    answer_in_gold = int(any(
        has_answer(q["paras"][pid]["sentences"][sidx], q["answer"])
        for pid, para in enumerate(q["paras"])
        for sidx in range(len(para["sentences"]))
        if (para["title"], sidx) in gold_sents
    ))
    return {
        "aic": aic,
        "ga_aic": ga_aic,
        "answer_in_gold": answer_in_gold,
        # SIC 仅表示每个金标段落至少有一句进入打包结果，不是句子级全覆盖。
        "sic": int(cov_para >= 1.0 - 1e-9),
        "gold_para_cov": round(cov_para, 4),
        "gold_sent_cov": round(cov_sent, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bert", choices=list(MODELS))
    ap.add_argument("--budget", type=int, default=224)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true",
                    help="only recompute packing and the AIC/SIC diagnostics; no reader weights needed")
    ap.add_argument("--output-dir", default=RESULTS,
                    help="directory for selector_e2e_*.jsonl (use a fresh one to avoid stale resume state)")
    ap.add_argument("--overwrite", action="store_true", help="overwrite an existing output file")
    args = ap.parse_args()

    qs = {q["id"]: q for q in load_questions(DATA)}
    rows = json.load(open(os.path.join(RESULTS, "selector_rows.json"), encoding="utf-8"))
    rows = [r for r in rows if r["K"] == args.k and r["strategy"] in STRATEGIES]
    if args.limit:
        rows = rows[: args.limit]

    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, f"selector_e2e_{args.model}_b{args.budget}.jsonl")
    if args.overwrite and os.path.exists(out):
        os.remove(out)
    if args.dry_run:
        ref = {}
        if os.path.exists(out):
            with open(out, encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    ref[(r["strategy"], r["qid"])] = r
        n = bad = 0
        aic = sic = 0
        for row in rows:
            q = qs.get(row["qid"])
            if q is None:
                continue
            chosen, _ = pack_selected(q, row["selected"], args.budget)
            d = diagnostics(q, chosen)
            n += 1
            aic += d["aic"]
            sic += d["sic"]
            base = ref.get((row["strategy"], row["qid"]))
            if base is not None:
                old_aic = base.get("aic_prepack", base["aic"])
                old_sic = base.get("sic_prepack", base["sic"])
                if (old_aic, old_sic) != (d["aic"], d["sic"]):
                    bad += 1
        print("dry-run: %d rows, AIC=%.3f, SIC=%.3f" % (n, aic / n, sic / n))
        if ref:
            print("rows compared with %s: %d mismatch" % (os.path.basename(out), bad))
        return 0

    model_dir = os.path.join(ROOT, "models", MODELS[args.model])
    model_path = os.path.join(model_dir, "model_quantized.onnx")
    if not os.path.exists(model_path):
        model_path = os.path.join(model_dir, "model.onnx")
    if not os.path.exists(model_path):
        print("reader weights not found: %s" % model_path)
        print("put the ONNX export under models/ (see code/README.md) and rerun")
        return 2
    try:
        from onnx_reader import SquadReader, em_f1
    except ImportError as e:
        print("cannot import onnx_reader (%s); install requirements.txt first" % e)
        return 2
    reader = SquadReader(model_path, os.path.join(model_dir, "vocab.txt"))

    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as fh:
            for line in fh:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                done.add((r["strategy"], r["qid"]))

    missing = 0
    new = 0
    with open(out, "a", encoding="utf-8") as fh:
        for i, row in enumerate(rows):
            key = (row["strategy"], row["qid"])
            if key in done:
                continue
            q = qs.get(row["qid"])
            if q is None:
                missing += 1
                continue
            chosen, used = pack_selected(q, row["selected"], args.budget)
            if not chosen:
                missing += 1
                continue
            context = " ".join(
                f"{q['paras'][pid]['title']}: {sent}" for pid, _, sent in chosen
            )
            pred, score = reader.answer(q["question"], context)
            em, f1 = em_f1(pred, q["answer"])

            rec = {
                "qid": q["id"],
                "strategy": row["strategy"],
                "K": args.k,
                "budget": args.budget,
                "qtype": q["type"],
                "tokens_selected": row["Tokens"],
                "tokens_packed": used,
                "tokens_context_words": len(tokenize(context)),
                "para_recall": row["Recall"],
                "answer_acc_para": row["AnswerAcc"],
                "pred": pred,
                "reader_score": round(score, 4),
                "em": em,
                "f1": f1,
                "reader_model": args.model,
                # 兼容旧字段：逐句把标题拼回后的词数（标题会重复计数）。
                "tokens": sum(
                    len(tokenize(q["paras"][pid]["title"] + " . " + s))
                    for pid, _, s in chosen
                ),
            }
            rec.update(diagnostics(q, chosen))
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            new += 1
            if new % 40 == 0:
                print(f"[{args.model} b{args.budget}] {i + 1}/{len(rows)}", flush=True)

    print(f"done: {new} new rows, {missing} skipped -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())