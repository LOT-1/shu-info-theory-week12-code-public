"""ONNX SQuAD2 阅读器（不依赖 torch/transformers）。"""
from __future__ import annotations

import re
import string
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

from wordpiece import WordPiece, CLS, SEP

MAX_LEN = 384


class SquadReader:
    def __init__(self, model_path: str, vocab_path: str):
        self.sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.inputs = [i.name for i in self.sess.get_inputs()]
        self.outputs = [o.name for o in self.sess.get_outputs()]
        self.wp = WordPiece(vocab_path)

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

    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        x = x - x.max()
        e = np.exp(x)
        return e / e.sum()

    def _decode(self, ids: List[int]) -> str:
        inv = {v: k for k, v in self.wp.vocab.items()}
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
    # HotpotQA 官方规则：是非题和 no answer 必须完全匹配，否则 EM/F1 都为 0。
    if g in ("yes", "no", "no answer") and p != g:
        return 0.0, 0.0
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
    return em, 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0