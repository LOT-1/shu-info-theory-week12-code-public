"""End-to-end closure for the segment selector.

The selector experiment reports paragraph-level answer availability.  This
script answers the next question: if the selected paragraphs are expanded to
sentences and truncated to the same word budget, does the gain survive to the
reader's F1?

Packing rule: walk the selected paragraphs in selector order, walk each
paragraph's sentences in original order, and greedily add a sentence when it
fits the remaining budget (otherwise skip it and continue).  This is the same
"first-fit under budget" rule used for the reported numbers, applied to a fixed
paragraph order instead of a score order.

The diagnostics written next to the reader scores are:
  AIC  -- the answer string appears in the packed context;
  SIC  -- every gold paragraph contributes at least one packed sentence;
  gold_para_cov / gold_sent_cov -- the underlying coverage rates.

Usage:
    python code/run_e2e.py --model bert --budget 224
    python code/run_e2e.py --model distil2 --budget 224

The reader weights (ONNX) are not shipped; without them the script stops after
checking the inputs.  With them, it appends rows to
results/selector_e2e_<model>_b<budget>.jsonl and skips rows already present.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys

from common import load_questions, tokenize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")
MODELS = {
    "bert": "bert-squad2-onnx",
    "distil2": "distilbert-squad2b-onnx",
}
STRATEGIES = ("BM25", "BM25+MMR", "Graph-BM25", "IG-Graph")


def has_answer(text, answer):
    text_l = re.sub(r"\s+", " ", text.lower())
    ans = re.sub(r"\s+", " ", answer.lower().strip())
    if not ans:
        return False
    if re.fullmatch(r"[a-z0-9 .\-']+", ans):
        return re.search(r"\b" + re.escape(ans) + r"\b", text_l) is not None
    return ans in text_l


def pack_selected(q, titles, budget):
    """Expand selected titles to sentences and first-fit them under budget."""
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
    args = ap.parse_args()

    qs = {q["id"]: q for q in load_questions(DATA)}
    rows = json.load(open(os.path.join(RESULTS, "selector_rows_ig.json"), encoding="utf-8"))
    rows = [r for r in rows if r["K"] == args.k and r["strategy"] in STRATEGIES]
    if args.limit:
        rows = rows[: args.limit]

    out = os.path.join(RESULTS, f"selector_e2e_{args.model}_b{args.budget}.jsonl")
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
            if base is not None and (base["aic"], base["sic"]) != (d["aic"], d["sic"]):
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
                "para_recall": row["Recall"],
                "answer_acc_para": row["AnswerAcc"],
                "pred": pred,
                "reader_score": round(score, 4),
                "em": em,
                "f1": f1,
                "reader_model": args.model,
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