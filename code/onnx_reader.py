"""Minimal BERT WordPiece tokenizer + ONNX SQuAD2 reader (no torch/transformers)."""
from __future__ import annotations

import json
import re
import string
import unicodedata
from typing import Dict, List, Tuple

import numpy as np
import onnxruntime as ort

PAD, UNK, CLS, SEP = 0, 100, 101, 102
MAX_LEN = 384


def _is_punctuation(ch: str) -> bool:
    cp = ord(ch)
    if 33 <= cp <= 47 or 58 <= cp <= 64 or 91 <= cp <= 96 or 123 <= cp <= 126:
        return True
    return unicodedata.category(ch).startswith("P")


def _is_control(ch: str) -> bool:
    if ch in ("\t", "\n", "\r"):
        return False
    return unicodedata.category(ch).startswith("C")


def basic_tokenize(text: str) -> List[str]:
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    text = text.lower()
    text = "".join(" " if _is_control(c) else c for c in text)
    text = "".join(" " if c.isspace() else c for c in text)
    out: List[str] = []
    word = ""
    for ch in text:
        if ch == " ":
            if word:
                out.append(word)
                word = ""
        elif _is_punctuation(ch):
            if word:
                out.append(word)
                word = ""
            out.append(ch)
        else:
            word += ch
    if word:
        out.append(word)
    return out


class WordPiece:
    def __init__(self, tokenizer_json: str):
        with open(tokenizer_json, encoding="utf-8") as f:
            obj = json.load(f)
        model = obj["model"]
        self.vocab: Dict[str, int] = model["vocab"]
        self.unk = model.get("unk_token", "[UNK]")
        self.max_chars = 100

    def tokenize_word(self, word: str) -> List[str]:
        if len(word) > self.max_chars:
            return [self.unk]
        toks: List[str] = []
        start = 0
        while start < len(word):
            end = len(word)
            cur = None
            while start < end:
                piece = word[start:end]
                if start > 0:
                    piece = "##" + piece
                if piece in self.vocab:
                    cur = piece
                    break
                end -= 1
            if cur is None:
                return [self.unk]
            toks.append(cur)
            start = end
        return toks

    def encode(self, text: str, add_special: bool = True) -> List[int]:
        ids: List[int] = [CLS] if add_special else []
        for w in basic_tokenize(text):
            ids.extend(self.vocab.get(t, UNK) for t in self.tokenize_word(w))
        if add_special:
            ids.append(SEP)
        return ids


class SquadReader:
    def __init__(self, model_path: str, vocab_path: str):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self.vocab: Dict[str, int] = {}
        with open(vocab_path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                self.vocab[line.rstrip("\n")] = i
        self.wp = WordPiece.__new__(WordPiece)
        self.wp.vocab = self.vocab
        self.wp.unk = "[UNK]"
        self.wp.max_chars = 100

    def answer(self, question: str, context: str) -> Tuple[str, float]:
        q_ids = self.wp.encode(question, add_special=False)
        c_ids = self.wp.encode(context, add_special=False)
        while len(q_ids) + len(c_ids) + 3 > MAX_LEN and c_ids:
            c_ids.pop()
        input_ids = [CLS] + q_ids + [SEP] + c_ids + [SEP]
        token_type = [0] * (len(q_ids) + 2) + [1] * (len(c_ids) + 1)
        attention = [1] * len(input_ids)
        feeds = {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "attention_mask": np.array([attention], dtype=np.int64),
            "token_type_ids": np.array([token_type], dtype=np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in self.inputs}
        outs = self.sess.run(None, feeds)
        start_logits, end_logits = outs[0][0], outs[1][0]
        start_p = self._softmax(start_logits)
        end_p = self._softmax(end_logits)
        null = start_p[0] + end_p[0]
        best = (null, 0, 0)
        ctx_start = len(q_ids) + 2
        for s in range(ctx_start, len(input_ids) - 1):
            for e in range(s, min(s + 30, len(input_ids) - 1)):
                score = start_p[s] + end_p[e]
                if score > best[0]:
                    best = (score, s, e)
        if best[1] == 0:
            return "", float(best[0])
        tokens = [input_ids[i] for i in range(best[1], best[2] + 1)]
        return self._decode(tokens), float(best[0])

    def answer_standard(self, question: str, context: str, threshold: float = 0.0) -> Tuple[str, float]:
        """SQuAD2-style null score on raw logits.

        score_null = start[CLS] + end[CLS]; score_span = max_{i<=j} start[i] +
        end[j].  The reader abstains when score_null - score_span > threshold.
        Unlike ``answer`` this compares raw logits, not softmax probabilities.
        """
        q_ids = self.wp.encode(question, add_special=False)
        c_ids = self.wp.encode(context, add_special=False)
        while len(q_ids) + len(c_ids) + 3 > MAX_LEN and c_ids:
            c_ids.pop()
        input_ids = [CLS] + q_ids + [SEP] + c_ids + [SEP]
        token_type = [0] * (len(q_ids) + 2) + [1] * (len(c_ids) + 1)
        attention = [1] * len(input_ids)
        feeds = {
            "input_ids": np.array([input_ids], dtype=np.int64),
            "attention_mask": np.array([attention], dtype=np.int64),
            "token_type_ids": np.array([token_type], dtype=np.int64),
        }
        feeds = {k: v for k, v in feeds.items() if k in self.inputs}
        outs = self.sess.run(None, feeds)
        start_logits, end_logits = outs[0][0], outs[1][0]
        null = float(start_logits[0] + end_logits[0])
        ctx_start = len(q_ids) + 2
        best = (-1e9, 0, 0)
        for s in range(ctx_start, len(input_ids) - 1):
            e_hi = min(s + 30, len(input_ids) - 1)
            vals = start_logits[s] + end_logits[s : e_hi + 1]
            j = int(np.argmax(vals))
            score = float(vals[j])
            if score > best[0]:
                best = (score, s, s + j)
        margin = null - best[0]
        if margin > threshold or best[1] == 0:
            return "", margin
        tokens = [input_ids[i] for i in range(best[1], best[2] + 1)]
        return self._decode(tokens), margin

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    def _decode(self, ids: List[int]) -> str:
        inv = {v: k for k, v in self.vocab.items()}
        words = []
        for i in ids:
            w = inv.get(i, "")
            if w.startswith("##"):
                if words:
                    words[-1] += w[2:]
                else:
                    words.append(w[2:])
            elif w not in ("[CLS]", "[SEP]", "[PAD]"):
                words.append(w)
        return " ".join(words).strip()


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def em_f1(pred: str, gold: str) -> Tuple[float, float]:
    p, g = normalize_answer(pred), normalize_answer(gold)
    em = float(p == g)
    if not p or not g:
        return em, float(p == g)
    pt, gt = p.split(), g.split()
    common = 0
    from collections import Counter

    for w, c in (Counter(pt) & Counter(gt)).items():
        common += c
    if common == 0:
        return em, 0.0
    prec, rec = common / len(pt), common / len(gt)
    return em, 2 * prec * rec / (prec + rec)
