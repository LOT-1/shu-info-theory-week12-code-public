"""Evaluation metrics: evidence recall, redundancy, cost, answer matching."""
import re
from collections import Counter

from common import content_tokens, tokenize

ARTICLES = {"a", "an", "the"}


def norm_answer(s):
    s = s.lower()
    s = re.sub(r"[^\w\s]", "", s)
    s = " ".join(w for w in s.split() if w not in ARTICLES)
    return s


def exact_match(pred, gold):
    return 1.0 if norm_answer(pred) == norm_answer(gold) else 0.0


def f1(pred, gold):
    p = norm_answer(pred).split()
    g = norm_answer(gold).split()
    if not p or not g:
        return float(norm_answer(pred) == norm_answer(gold))
    common = Counter(p) & Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec = same / len(p)
    rec = same / len(g)
    return 2 * prec * rec / (prec + rec)


def gold_titles(q):
    return sorted({t for t, _ in q["sf"]})


def para_recall(selected, q):
    gold = set(gold_titles(q))
    if not gold:
        return 0.0
    return len(gold & set(selected)) / len(gold)


def sentence_recall(selected, q):
    gold = set(q["sf"])
    if not gold:
        return 0.0
    return sum(1 for (t, _) in gold if t in selected) / len(gold)


def _text_map(q):
    return {p["title"]: p["text"] for p in q["paras"]}


def redundancy(selected, q):
    tm = _text_map(q)
    texts = [tm.get(t, "") for t in selected]
    toks = [content_tokens(t) for t in texts]
    total = sum(len(t) for t in toks)
    if total == 0:
        return 0.0
    uniq = len({x for t in toks for x in t})
    return 1.0 - uniq / total


def token_cost(selected, q):
    tm = _text_map(q)
    return sum(len(tm.get(t, "").split()) for t in selected)


def answer_paragraph_recall(selected, q):
    """Whether the gold answer string appears in any selected paragraph."""
    ans = norm_answer(q["answer"])
    if not ans:
        return 0.0
    tm = _text_map(q)
    for t in selected:
        text = norm_answer(tm.get(t, ""))
        if re.search(r"\b" + re.escape(ans) + r"\b", text):
            return 1.0
    return 0.0
