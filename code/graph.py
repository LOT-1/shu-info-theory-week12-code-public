"""Lightweight paragraph graph: entity sharing, title cross-reference, lexical overlap."""
import re
from collections import Counter

from common import content_tokens, tfidf_vector, cosine, normalize_scores

CAP_SPAN = re.compile(r"[A-Z][A-Za-z0-9'\u2019\-\.]*(?:\s+(?:of\s+|the\s+)?[A-Z][A-Za-z0-9'\u2019\-\.]*)*")

# Capitalised tokens that are almost never entities.
NON_ENTITY = {
    "the", "a", "an", "in", "on", "at", "by", "for", "from", "with", "as", "is", "was", "were",
    "are", "he", "she", "it", "they", "his", "her", "its", "their", "this", "that", "these",
    "those", "after", "before", "during", "however", "although", "while", "when", "where",
    "who", "which", "what", "why", "how", "also", "but", "and", "or", "if", "then", "there",
    "here", "one", "two", "three", "first", "second", "later", "since", "because", "both",
    "some", "many", "most", "all", "no", "not", "new", "other", "such", "only", "same",
}


def extract_entities(text, stats, max_freq_rank=250):
    """Return normalised entity strings mentioned in the text.

    Heuristic: capitalised spans, dropping single tokens that are frequent lowercase words
    in the corpus (those are sentence-initial noise rather than names).
    """
    ents = set()
    for m in CAP_SPAN.finditer(text):
        span = m.group(0).strip(" .,")
        span = re.sub(r"\s+", " ", span)
        if not span:
            continue
        low = span.lower()
        if low in NON_ENTITY:
            continue
        toks = low.split()
        if len(toks) == 1 and toks[0] in NON_ENTITY:
            continue
        if len(toks) > 6:
            continue
        ents.add(low)
    return ents


def title_in_text(title, text_lower):
    t = title.lower()
    if not t:
        return False
    if t in text_lower:
        return True
    # allow parenthetical disambiguation, e.g. "Ed Wood (film)" -> "Ed Wood"
    base = re.sub(r"\s*\(.*?\)", "", t).strip()
    return bool(base) and base in text_lower


class ParaGraph:
    """Node = paragraph; edge = weighted evidence of shared context."""

    def __init__(self, q, stats):
        self.q = q
        self.titles = [p["title"] for p in q["paras"]]
        self.texts = {p["title"]: p["text"] for p in q["paras"]}
        self.lower = {p["title"]: p["text"].lower() for p in q["paras"]}
        self.ent = {}
        for p in q["paras"]:
            e = extract_entities(p["text"], stats)
            e.add(p["title"].lower())
            self.ent[p["title"]] = e
        idf = stats.term_idf
        self.w_ent = {}
        self.w_title = {}
        self.w_cos = {}
        from common import STOP
        vec = {
            p["title"]: tfidf_vector([t for t in p["tokens"] if t not in STOP], stats)
            for p in q["paras"]
        }
        for i, a in enumerate(self.titles):
            for b in self.titles[i + 1:]:
                ea, eb = self.ent[a], self.ent[b]
                shared = ea & eb
                union = ea | eb
                num = sum(idf(t) for t in shared)
                den = sum(idf(t) for t in union) or 1.0
                self.w_ent[(a, b)] = num / den
                self.w_title[(a, b)] = 1.0 if (title_in_text(b, self.lower[a]) or title_in_text(a, self.lower[b])) else 0.0
                self.w_cos[(a, b)] = cosine(vec[a], vec[b])
        self.weight = {}
        for pair in self.w_ent:
            w = 0.45 * self.w_ent[pair] + 0.35 * self.w_title[pair] + 0.20 * self.w_cos[pair]
            if w >= 0.02:
                self.weight[pair] = w

    def neighbours(self, node):
        out = {}
        for (a, b), w in self.weight.items():
            if a == node:
                out[b] = w
            elif b == node:
                out[a] = w
        return out

    def ppr(self, seed_scores, alpha=0.6, iters=15):
        """Personalised PageRank with the BM25 distribution as restart vector."""
        nodes = self.titles
        s = normalize_scores(seed_scores)
        total = sum(s.values()) or 1.0
        seed = {n: s.get(n, 0.0) / total for n in nodes}
        deg = {n: sum(self.neighbours(n).values()) for n in nodes}
        p = dict(seed)
        for _ in range(iters):
            new = {n: 0.0 for n in nodes}
            for n in nodes:
                if deg[n] <= 0:
                    continue
                for m, w in self.neighbours(n).items():
                    new[m] += p[n] * w / deg[n]
            p = {n: alpha * new[n] + (1 - alpha) * seed[n] for n in nodes}
        return p


def build_graphs(questions, stats):
    return {q["id"]: ParaGraph(q, stats) for q in questions}
