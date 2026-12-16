"""按公开词表重建阅读器实际输入，复核 AIC、支持段覆盖率与输入长度。

不需要 ONNX 权重：沿用已保存的预测（f1/em/pred 不变），只重算输入侧诊断。
"""
import argparse
import collections
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_questions, tokenize
from metrics import answer_contains
from wordpiece import WordPiece
from run_e2e import pack_selected

RES = os.path.join(ROOT, "results")
DATA = os.path.join(ROOT, "data", "hotpot_dev_distractor_v1.parquet")


def run_diag(q, chosen):
    gold_paras = sorted({t for t, _ in q["sf"]})
    gold_sents = {(t, sid) for t, sid in q["sf"]}
    chosen_titles = {q["paras"][pid]["title"] for pid, _, _ in chosen}
    chosen_pairs = {(q["paras"][pid]["title"], sidx) for pid, sidx, _ in chosen}
    cov_para = len(chosen_titles & set(gold_paras)) / len(gold_paras)
    cov_sent = len(chosen_pairs & gold_sents) / len(gold_sents)
    aic = int(any(answer_contains(s, q["answer"]) for _, _, s in chosen))
    ga_aic = int(any(
        answer_contains(s, q["answer"])
        for pid, sidx, s in chosen
        if (q["paras"][pid]["title"], sidx) in gold_sents
    ))
    return {
        "aic": aic,
        "ga_aic": ga_aic,
        "sic": int(cov_para >= 1.0 - 1e-9),
        "gold_para_cov": round(cov_para, 4),
        "gold_sent_cov": round(cov_sent, 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", default=os.path.join(ROOT, "code", "vocab_uncased.txt"))
    ap.add_argument("--max-len", type=int, default=384)
    args = ap.parse_args()

    wp = WordPiece(args.vocab)
    qs = {q["id"]: q for q in load_questions(DATA)}
    rows = json.load(open(os.path.join(RES, "selector_rows.json"), encoding="utf-8"))
    sel = {(r["strategy"], r["qid"]): r for r in rows if r["K"] == 3}

    summary = {}
    for tag, fname in (("bert", "selector_e2e_bert_b224.jsonl"),
                       ("distil2", "selector_e2e_distil2_b224.jsonl")):
        path = os.path.join(RES, fname)
        recs = [json.loads(l) for l in open(path, encoding="utf-8")]
        out_recs = []
        stats = collections.defaultdict(list)
        for r in recs:
            q = qs[r["qid"]]
            row = sel[(r["strategy"], r["qid"])]
            chosen, used = pack_selected(q, row["selected"], r["budget"])
            d_all = run_diag(q, chosen)
            r["tokens_packed"] = used

            chunks = [f"{q['paras'][pid]['title']}: {sent}" for pid, _, sent in chosen]
            context = " ".join(chunks)
            r["tokens_context_words"] = len(tokenize(context))
            q_ids = wp.encode(q["question"], add_special=False)
            chunk_ids = [wp.encode(c, add_special=False) for c in chunks]
            c_all = [x for ids in chunk_ids for x in ids]
            r["tokens_wordpiece_raw"] = len(q_ids) + len(c_all) + 3
            r["truncated"] = int(r["tokens_wordpiece_raw"] > args.max_len)
            max_c = args.max_len - len(q_ids) - 3
            visible = []
            cum = 0
            for (pid, sidx, s), ids in zip(chosen, chunk_ids):
                if cum + len(ids) <= max_c:
                    visible.append((pid, sidx, s))
                    cum += len(ids)
                else:
                    break
            d_vis = run_diag(q, visible)
            # 主字段按阅读器实际可见的句子计算；另存打包前的值以便对照。
            for k in ("aic", "ga_aic", "sic", "gold_para_cov", "gold_sent_cov"):
                r[k] = d_vis[k]
                r[k + "_prepack"] = d_all[k]
            r["visible_sentences"] = len(visible)
            r["chosen_sentences"] = len(chosen)
            out_recs.append(r)
            stats[r["strategy"]].append(r)

        # 写回 JSONL（新增 / 更新诊断字段，保留预测与 F1/EM）
        with open(path, "w", encoding="utf-8") as f:
            for r in out_recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        summary[tag] = {}
        for strategy in ("BM25", "BM25+MMR", "Graph-BM25", "Graph-Cover"):
            rr = stats[strategy]
            summary[tag][strategy] = {
                "n": len(rr),
                "aic": sum(r["aic"] for r in rr) / len(rr),
                "aic_prepack": sum(r["aic_prepack"] for r in rr) / len(rr),
                "sic": sum(r["sic"] for r in rr) / len(rr),
                "sic_prepack": sum(r["sic_prepack"] for r in rr) / len(rr),
                "gold_sent_cov": sum(r["gold_sent_cov"] for r in rr) / len(rr),
                "gold_sent_cov_prepack": sum(r["gold_sent_cov_prepack"] for r in rr) / len(rr),
                "tokens_context_mean": sum(r["tokens_context_words"] for r in rr) / len(rr),
                "tokens_context_max": max(r["tokens_context_words"] for r in rr),
                "context_words_gt224": sum(r["tokens_context_words"] > 224 for r in rr),
                "wordpiece_mean": sum(r["tokens_wordpiece_raw"] for r in rr) / len(rr),
                "wordpiece_max": max(r["tokens_wordpiece_raw"] for r in rr),
                "truncated_rows": sum(r["truncated"] for r in rr),
                "aic_changed_by_truncation": sum(r["aic"] != r["aic_prepack"] for r in rr),
                "sic_changed_by_truncation": sum(r["sic"] != r["sic_prepack"] for r in rr),
                "sic1_sent_cov_lt1": sum(r["sic"] == 1 and r["gold_sent_cov"] < 1.0 - 1e-9 for r in rr),
            }
        print(tag, json.dumps(summary[tag], ensure_ascii=False, indent=1))

    with open(os.path.join(RES, "reader_input_audit.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()