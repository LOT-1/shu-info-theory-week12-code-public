"""评测指标。"""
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


def answer_contains(text, answer):
    """统一的答案串匹配：归一化后按词边界匹配。"""
    ans = norm_answer(answer)
    if not ans:
        return False
    hay = norm_answer(text)
    return re.search(r"\b" + re.escape(ans) + r"\b", hay) is not None


def redundancy(selected, q):
    tm = _text_map(q)
    texts = [tm.get(t, "") for t in selected]
    toks = [set(content_tokens(t)) for t in texts]
    total = sum(len(t) for t in toks)
    if total == 0:
        return 0.0
    uniq = len(set().union(*toks))
    return 1.0 - uniq / total


def token_cost(selected, q):
    tm = _text_map(q)
    return sum(len(tm.get(t, "").split()) for t in selected)


def answer_paragraph_recall(selected, q):
    """选中的段落里是否出现答案串。"""
    tm = _text_map(q)
    return 1.0 if any(answer_contains(tm.get(t, ""), q["answer"]) for t in selected) else 0.0
