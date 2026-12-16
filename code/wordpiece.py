"""基础 WordPiece 分词，只依赖标准库。"""
from __future__ import annotations

import json
import unicodedata
from typing import Dict, List

PAD, UNK, CLS, SEP = 0, 100, 101, 102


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
    def __init__(self, vocab_source):
        """vocab_source 可以是 vocab.txt 路径，也可以是 tokenizer.json 路径。"""
        self.max_chars = 100
        self.unk = "[UNK]"
        if str(vocab_source).endswith(".json"):
            with open(vocab_source, encoding="utf-8") as f:
                obj = json.load(f)
            self.vocab: Dict[str, int] = obj["model"]["vocab"]
        else:
            self.vocab = {}
            with open(vocab_source, encoding="utf-8") as f:
                for i, line in enumerate(f):
                    self.vocab[line.rstrip("\n")] = i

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