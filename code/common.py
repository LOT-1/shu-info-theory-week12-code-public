"""Shared utilities: data loading, tokenisation, corpus statistics, BM25."""
import re
import math
from collections import Counter

TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")

STOP = set("""a an the and or but if while of to in on at by for with about against between
into through during before after above below from up down out off over under again further
then once here there when where why how all any both each few more most other some such
no nor not only own same so than too very can will just don should now i you he she it
we they me him her them my your his its our their this that these those what which who
whom whose been being was were is are am has have had do does did done also may might must
would could shall us our""".split())


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


def content_tokens(text):
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


def load_questions(path):
    """Read the HotpotQA dev-distractor parquet into plain dicts."""
    import pyarrow.parquet as pq
    table = pq.read_table(path)
    rows = table.to_pylist()
    out = []
    for r in rows:
        ctx = r["context"]
        titles = list(ctx["title"])
        sents = list(ctx["sentences"])
        paras = []
        for t, s in zip(titles, sents):
            s = [x.strip() for x in s]
            text = " ".join(s)
            # the title is part of the node text: it is the strongest single relevance cue
            index_text = t + " . " + text
            paras.append(
                {
                    "title": t,
                    "sentences": s,
                    "text": text,
                    "tokens": tokenize(index_text),
                }
            )
        sf = []
        sfa = r["supporting_facts"]
        for t, sid in zip(sfa["title"], sfa["sent_id"]):
            sf.append((t, int(sid)))
        out.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "type": r["type"],
                "level": r["level"],
                "titles": titles,
                "paras": paras,
                "sf": sf,
            }
        )
    return out


class CorpusStats:
    """Background statistics collected over every paragraph used in the experiment."""

    def __init__(self, questions):
        self.df = Counter()
        self.tf_total = Counter()
        self.n_docs = 0
        self.total_len = 0
        self.doc_len = {}
        for q in questions:
            for p in q["paras"]:
                toks = p["tokens"]
                self.n_docs += 1
                self.total_len += len(toks)
                self.doc_len[(q["id"], p["title"])] = len(toks)
                for t in set(toks):
                    self.df[t] += 1
                self.tf_total.update(toks)
        self.avgdl = self.total_len / max(1, self.n_docs)
        self.idf = {}
        N = self.n_docs
        for t, d in self.df.items():
            self.idf[t] = math.log(1 + (N - d + 0.5) / (d + 0.5))
        self.unigram_total = sum(self.tf_total.values())
        self.vocab = len(self.tf_total)

    def term_idf(self, t):
        # unseen terms get the maximum idf
        return self.idf.get(t, math.log(1 + (self.n_docs + 0.5) / 0.5))

    def log_prior(self, term):
        c = self.tf_total.get(term, 0)
        return math.log((c + 1) / (self.unigram_total + self.vocab))


def bm25_scores(query_tokens, paras, stats, k1=1.2, b=0.75):
    """Okapi BM25 with corpus-level IDF; returns a dict title -> score."""
    q_terms = [t for t in query_tokens if t not in STOP]
    q_counts = Counter(q_terms)
    scores = {}
    for p in paras:
        toks = p["tokens"]
        dl = len(toks)
        tf = Counter(toks)
        s = 0.0
        for t, qf in q_counts.items():
            f = tf.get(t, 0)
            if f == 0:
                continue
            idf = stats.term_idf(t)
            s += idf * (f * (k1 + 1)) / (f + k1 * (1 - b + b * dl / stats.avgdl))
        scores[p["title"]] = s
    return scores


def normalize_scores(scores):
    if not scores:
        return {}
    mx = max(scores.values())
    if mx <= 0:
        return {k: 0.0 for k in scores}
    return {k: v / mx for k, v in scores.items()}


def tfidf_vector(tokens, stats):
    tf = Counter(tokens)
    vec = {}
    for t, c in tf.items():
        vec[t] = (1 + math.log(c)) * stats.term_idf(t)
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    return {t: v / norm for t, v in vec.items()}


def cosine(u, v):
    if len(u) > len(v):
        u, v = v, u
    return sum(val * v.get(t, 0.0) for t, val in u.items())
