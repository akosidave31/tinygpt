"""Character-level tokenizer: one token per character."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Sequence


class CharTokenizer:
    """Maps each character of a fixed vocabulary to an integer id and back.

    The vocabulary is the sorted set of characters in the fitting text, so the
    same text always gives the same ids.
    """

    def __init__(self, chars: Sequence[str]) -> None:
        chars = list(chars)
        if not chars:
            raise ValueError("Vocabulary is empty")
        for c in chars:
            if not isinstance(c, str) or len(c) != 1:
                raise ValueError(f"Each vocabulary entry must be one character, got {c!r}")
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary contains duplicate characters")
        self.chars: List[str] = chars
        self.stoi: Dict[str, int] = {c: i for i, c in enumerate(chars)}

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build a vocabulary from empty text")
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, text: str, strict: bool = True) -> List[int]:
        """Text -> ids. strict=True raises on unknown characters; strict=False drops them."""
        if strict:
            unknown = sorted(set(text).difference(self.stoi))
            if unknown:
                raise ValueError(
                    f"{len(unknown)} character(s) not in the vocabulary: {unknown[:10]!r}")
            return [self.stoi[c] for c in text]
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Iterable[int]) -> str:
        """Ids -> text. Accepts a list of ints or a 1-D tensor."""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        n = len(self.chars)
        out: List[str] = []
        for i in ids:
            i = int(i)
            if not 0 <= i < n:
                raise ValueError(f"Token id {i} is outside the vocabulary (size {n})")
            out.append(self.chars[i])
        return "".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "char", "version": 1, "chars": list(self.chars)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CharTokenizer":
        if d.get("type") != "char":
            raise ValueError(f"Not a character tokenizer: type={d.get('type')!r}")
        return cls(d["chars"])

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=1)
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def __eq__(self, other: object) -> bool:
        return isinstance(other, CharTokenizer) and self.chars == other.chars

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size})"
