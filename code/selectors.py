"""Retrieval strategies, including the information-gain node selector."""
import math
import re
from collections import Counter, defaultdict

from common import content_tokens, tokenize, bm25_scores, normalize_scores, tfidf_vector, cosine, STOP

BOOLEAN_START = re.compile(
    r"^(were|was|is|are|did|does|do|has|have|had|can|could|will|would|should|am)\b", re.I
)
Q_PATTERNS = {
    "date": re.compile(r"\b(when|what year|which year|in what year|what date|which decade|how long)\b", re.I),
    "number": re.compile(r"\b(how many|how much|how old|what number|which number)\b", re.I),
    "person": re.compile(r"\b(who|whose|which (person|actor|actress|director|singer|artist|scientist|writer|composer|politician|player|author|painter))\b", re.I),
    "place": re.compile(r"\b(where|which (city|country|state|county|region|continent|province|town|village))\b", re.I),
}

YEAR_RE = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
QUOTED_RE = re.compile(r"[\"\u201c]([^\"\u201d]{2,40})[\"\u201d]")


def answer_type(q):
    text = q["question"]
    if BOOLEAN_START.match(text.strip()):
        return "boolean"
    for t, pat in Q_PATTERNS.items():
        if pat.search(text):
            return t
    return "entity"


def candidate_table(q, atype, stats, q_terms=None):
    """Per-paragraph candidate answers, keyed by normalised surface form.

    Only occurrences in sentences that share a content term with the question are kept:
    an answer candidate that never co-occurs with the question is noise for the belief.
    """
    table = {}
    q_terms = q_terms or {t for t in content_tokens(q["question"])}
    from graph import extract_entities
    for p in q["paras"]:
        cands = defaultdict(float)
        for sent in p["sentences"]:
            low = sent.lower()
            overlap = len(q_terms & set(content_tokens(sent)))
            if overlap == 0:
                continue
            wgt = 1.0 + 0.5 * min(overlap, 4)
            if atype == "date":
                hits = [(m.group(1), 1.0) for m in YEAR_RE.finditer(sent)]
            elif atype == "number":
                hits = [(m.group(0), 1.0) for m in NUM_RE.finditer(sent)]
            elif atype in ("person", "place", "entity"):
                hits = []
                for e in extract_entities(sent, stats):
                    if atype == "person" and len(e.split()) > 4:
                        continue
                    if re.search(r"\d", e):
                        continue
                    hits.append((e, 1.0))
                if atype == "entity":
                    hits += [(m.group(1).strip().lower(), 0.8) for m in QUOTED_RE.finditer(sent)]
            else:
                hits = []
            for c, base in hits:
                cands[c] += base * wgt
        table[p["title"]] = dict(cands)
    return table


class InfoGainSelector:
    """Greedy selection maximising information gain about the answer,
    with an explicit novelty term and graph support."""

    def __init__(self, q, graph, stats, params=None):
        self.q = q
        self.graph = graph
        self.stats = stats
        self.p = params or {}
        self.atype = answer_type(q)
        self.table = candidate_table(q, self.atype, stats)
        self.all_cands = sorted({c for t in self.table.values() for c in t})
        self.prior = {}
        for c in self.all_cands:
            toks = c.split()
            lp = sum(stats.log_prior(t) for t in toks) / max(1, len(toks))
            self.prior[c] = lp
        self.rel = normalize_scores(bm25_scores(tokenize(q["question"]), q["paras"], stats))
        qtext = q["question"].lower()
        # paragraphs whose title is named in the question: the entities the question starts from
        self.q_titles = []
        for p in q["paras"]:
            base = re.sub(r"\s*\(.*?\)", "", p["title"]).strip().lower()
            if base and len(base) > 2 and re.search(r"\b" + re.escape(base) + r"\b", qtext):
                self.q_titles.append(p["title"])
        self.q_terms = set(tokenize(qtext))
        # idf-weighted token map per paragraph, for novelty
        self.tok_idf = {}
        for p in q["paras"]:
            d = {}
            for t in content_tokens(p["text"]):
                d[t] = self.stats.term_idf(t)
            self.tok_idf[p["title"]] = d
        self.token_sum = {t: sum(v.values()) for t, v in self.tok_idf.items()}

    def _evidence(self, selected, c):
        """Saturating evidence: the k-th paragraph restating the same candidate adds
        little, because those mentions are not independent observations."""
        vals = sorted(
            (
                self.rel.get(t, 0.0) * (1 + math.log(self.table[t].get(c, 0)))
                for t in selected
                if c in self.table[t]
            ),
            reverse=True,
        )
        lam = self.p.get("sat_lambda", 1.0)
        return sum(v / (1.0 + lam * i) for i, v in enumerate(vals))

    def _posterior_entropy(self, selected):
        if self.atype == "boolean" or not self.all_cands:
            return None
        beta = self.p.get("beta", 2.5)
        kappa = self.p.get("kappa", 0.6)
        logits = {}
        for c in self.all_cands:
            ev = self._evidence(selected, c)
            logits[c] = kappa * self.prior[c] + beta * ev
        mx = max(logits.values())
        z = sum(math.exp(v - mx) for v in logits.values())
        h = 0.0
        for v in logits.values():
            p = math.exp(v - mx) / z
            if p > 1e-12:
                h -= p * math.log(p)
        return h

    def _novelty(self, node, selected):
        covered = set()
        for t in selected:
            covered |= set(self.tok_idf[t])
        d = self.tok_idf[node]
        s = self.token_sum[node] or 1.0
        cov = sum(v for t, v in d.items() if t in covered)
        return 1.0 - cov / s

    def _graph_support(self, node, selected):
        if not selected:
            return 0.0
        best = 0.0
        for t in selected:
            pair = (node, t) if (node, t) in self.graph.weight else (t, node)
            best = max(best, self.graph.weight.get(pair, 0.0))
        return min(1.0, best * 2.0)

    def _pool(self, seed, M=5, edge_min=0.25):
        ranked = sorted(self.rel, key=lambda t: -self.rel[t])
        pool = set(ranked[:M])
        for t, w in self.graph.neighbours(seed).items():
            if w >= edge_min:
                pool.add(t)
        pool.discard(seed)
        return [p["title"] for p in self.q["paras"] if p["title"] in pool]

    def select(self, K):
        selected = []
        # seed: strongest combination of lexical relevance and graph centrality
        ppr = normalize_scores(self.graph.ppr(self.rel))
        seed_w = self.p.get("seed_graph", 0.3)
        start = max(self.rel, key=lambda t: self.rel[t] + seed_w * ppr[t])
        selected.append(start)
        pool = self._pool(start, M=self.p.get("pool_m", 5), edge_min=self.p.get("edge_min", 0.25))
        while len(selected) < K:
            h_before = self._posterior_entropy(selected)
            best, best_score = None, -1e9
            for t in pool:
                if t in selected:
                    continue
                if h_before is None:
                    ig = 0.0
                else:
                    h_after = self._posterior_entropy(selected + [t])
                    ig = h_before - h_after if h_after is not None else 0.0
                    if self.p.get("ig_norm", False) and h_before > 1e-9:
                        ig = max(0.0, ig) / h_before
                rel_t = self.rel.get(t, 0.0)
                nov = self._novelty(t, selected)
                g = self._graph_support(t, selected)
                uncovered = [x for x in self.q_titles if x not in selected]
                qt = (1.0 / len(uncovered)) if (t in uncovered and uncovered) else 0.0
                score = (
                    self.p.get("w_ig", 1.0) * ig
                    + self.p.get("w_rel", 0.35) * rel_t
                    + self.p.get("w_nov", 0.25) * nov
                    + self.p.get("w_graph", 0.35) * g
                    + self.p.get("w_qt", 0.0) * qt
                )
                if score > best_score:
                    best, best_score = t, score
            if best is None:
                break
            selected.append(best)
        return selected


def select_bm25(q, stats, K):
    s = bm25_scores(tokenize(q["question"]), q["paras"], stats)
    return [t for t, _ in sorted(s.items(), key=lambda x: -x[1])[:K]]


def select_tfidf(q, stats, K):
    qv = tfidf_vector(content_tokens(q["question"]), stats)
    sims = {p["title"]: cosine(qv, tfidf_vector(content_tokens(p["text"]), stats)) for p in q["paras"]}
    return [t for t, _ in sorted(sims.items(), key=lambda x: -x[1])[:K]]


def select_mmr(q, stats, K, lam=0.65):
    bm = bm25_scores(tokenize(q["question"]), q["paras"], stats)
    qv = tfidf_vector(content_tokens(q["question"]), stats)
    vecs = {p["title"]: tfidf_vector(content_tokens(p["text"]), stats) for p in q["paras"]}
    rel = normalize_scores(bm)
    selected = [max(rel, key=rel.get)]
    while len(selected) < K:
        best, best_v = None, -1e9
        for p in q["paras"]:
            t = p["title"]
            if t in selected:
                continue
            red = max(cosine(vecs[t], vecs[s]) for s in selected)
            v = lam * rel.get(t, 0.0) - (1 - lam) * red
            if v > best_v:
                best, best_v = t, v
        if best is None:
            break
        selected.append(best)
    return selected


def select_graph_bm25(q, graph, stats, K, alpha=0.5, restart=0.6):
    bm = bm25_scores(tokenize(q["question"]), q["paras"], stats)
    rel = normalize_scores(bm)
    ppr = normalize_scores(graph.ppr(bm, alpha=restart))
    mix = {t: (1 - alpha) * rel.get(t, 0.0) + alpha * ppr.get(t, 0.0) for t in rel}
    return [t for t, _ in sorted(mix.items(), key=lambda x: -x[1])[:K]]


def select_ig(q, graph, stats, K, params=None):
    return InfoGainSelector(q, graph, stats, params).select(K)
