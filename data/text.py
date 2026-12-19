"""Text cleaning and fast encoding for the ASCII character vocabulary (v0.3+)."""
from __future__ import annotations

import unicodedata
from typing import Dict, Optional

from data.tokenizer import CharTokenizer

# Common non-ASCII characters mapped to their plain ASCII look-alikes.
_REPLACE = {
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201b": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u00ab": '"', "\u00bb": '"', "\u2033": '"',
    "\u2010": "-", "\u2011": "-", "\u2012": "-", "\u2013": "-", "\u2014": "-", "\u2015": "-",
    "\u2212": "-", "\u2026": "...", "\u00a0": " ", "\u2009": " ", "\u202f": " ",
    "\u200b": "", "\ufeff": "", "\t": " ", "\r": "",
}
_TRANS = str.maketrans(_REPLACE)
# Control bytes to delete: everything below space except newline, plus DEL.
_DELETE = bytes([b for b in range(32) if b != 10]) + bytes([127])


def normalize_text(text: str) -> str:
    """Returns text that uses only newline and printable ASCII.

    Curly quotes, dashes and ellipses become ASCII; accents are stripped (e -> e);
    tabs become spaces; anything else outside ASCII (emoji, CJK, ...) is dropped.
    """
    if text.isascii():
        data = text.replace("\t", " ").encode("ascii")
    else:
        text = unicodedata.normalize("NFKD", text.translate(_TRANS))
        data = text.encode("ascii", "ignore")  # drops combining accents and other non-ASCII
    return data.translate(None, _DELETE).decode("ascii")


def id_table(tokenizer: CharTokenizer, extra: Optional[Dict[int, int]] = None) -> bytes:
    """A 256-entry byte -> token-id table for bytes.translate. Unmapped bytes become 255."""
    if tokenizer.vocab_size >= 255:
        raise ValueError("Fast byte encoding needs a vocabulary smaller than 255")
    table = bytearray([255]) * 256
    for ch, i in tokenizer.stoi.items():
        if ord(ch) < 128:
            table[ord(ch)] = i
    for byte, i in (extra or {}).items():
        table[byte] = i
    return bytes(table)


def ascii_ids(text: str, tokenizer: CharTokenizer,
              extra: Optional[Dict[int, int]] = None) -> bytes:
    """Encodes already-normalized ASCII text to token ids (one byte per token).

    Same result as tokenizer.encode(text), but runs in C, which matters for 200 MB of text.
    """
    out = text.encode("ascii").translate(id_table(tokenizer, extra))
    if 255 in out:
        raise ValueError("Text contains characters outside the tokenizer's vocabulary")
    return out
