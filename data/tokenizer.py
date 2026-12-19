"""Character-level tokenizer: one token per character, plus optional special tokens."""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterable, List, Sequence

# v0.3 vocabulary: newline plus the 95 printable ASCII characters (space to "~").
ASCII_CHARS: List[str] = ["\n"] + [chr(c) for c in range(32, 127)]


class CharTokenizer:
    """Maps each character of a fixed vocabulary to an integer id and back.

    Special tokens (for example "<|end|>") get the ids after the characters. They are
    never produced by encode(): typing "<|end|>" as text gives 7 ordinary characters,
    so user text cannot forge a special token. Code that formats chats inserts the
    special ids directly with special_id().
    """

    def __init__(self, chars: Sequence[str], specials: Sequence[str] = ()) -> None:
        chars = list(chars)
        specials = list(specials)
        if not chars:
            raise ValueError("Vocabulary is empty")
        for c in chars:
            if not isinstance(c, str) or len(c) != 1:
                raise ValueError(f"Each vocabulary entry must be one character, got {c!r}")
        if len(set(chars)) != len(chars):
            raise ValueError("Vocabulary contains duplicate characters")
        for s in specials:
            if not isinstance(s, str) or len(s) < 2:
                raise ValueError(f"Special tokens must be strings of 2+ characters, got {s!r}")
        if len(set(specials)) != len(specials):
            raise ValueError("Duplicate special tokens")
        self.chars: List[str] = chars
        self.specials: List[str] = specials
        self.stoi: Dict[str, int] = {c: i for i, c in enumerate(chars)}
        self.special_to_id: Dict[str, int] = {s: len(chars) + i for i, s in enumerate(specials)}

    @classmethod
    def fit(cls, text: str) -> "CharTokenizer":
        if not text:
            raise ValueError("Cannot build a vocabulary from empty text")
        return cls(sorted(set(text)))

    @classmethod
    def ascii(cls, specials: Sequence[str] = ()) -> "CharTokenizer":
        return cls(ASCII_CHARS, specials)

    @property
    def vocab_size(self) -> int:
        return len(self.chars) + len(self.specials)

    @property
    def num_chars(self) -> int:
        return len(self.chars)

    def special_id(self, name: str) -> int:
        try:
            return self.special_to_id[name]
        except KeyError:
            raise KeyError(f"Unknown special token {name!r}; have {self.specials}") from None

    def encode(self, text: str, strict: bool = True) -> List[int]:
        """Text -> ids. strict=True raises on unknown characters; strict=False drops them."""
        if strict:
            unknown = sorted(set(text).difference(self.stoi))
            if unknown:
                raise ValueError(
                    f"{len(unknown)} character(s) not in the vocabulary: {unknown[:10]!r}")
            return [self.stoi[c] for c in text]
        return [self.stoi[c] for c in text if c in self.stoi]

    def decode(self, ids: Iterable[int], skip_specials: bool = False) -> str:
        """Ids -> text. Special tokens print as their names unless skip_specials=True."""
        if hasattr(ids, "tolist"):
            ids = ids.tolist()
        n_chars, n_total = len(self.chars), self.vocab_size
        out: List[str] = []
        for i in ids:
            i = int(i)
            if 0 <= i < n_chars:
                out.append(self.chars[i])
            elif n_chars <= i < n_total:
                if not skip_specials:
                    out.append(self.specials[i - n_chars])
            else:
                raise ValueError(f"Token id {i} is outside the vocabulary (size {n_total})")
        return "".join(out)

    def to_dict(self) -> Dict[str, Any]:
        return {"type": "char", "version": 2, "chars": list(self.chars),
                "specials": list(self.specials)}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CharTokenizer":
        if d.get("type") != "char":
            raise ValueError(f"Not a character tokenizer: type={d.get('type')!r}")
        return cls(d["chars"], d.get("specials", []))  # v0.1 files have no specials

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
        return (isinstance(other, CharTokenizer) and self.chars == other.chars
                and self.specials == other.specials)

    def __repr__(self) -> str:
        return f"CharTokenizer(vocab_size={self.vocab_size}, specials={self.specials})"
