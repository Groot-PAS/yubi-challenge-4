"""Unicode, homoglyph, zero-width, and leetspeak normalization with span mapping.

Adversarial callers and agents can obfuscate policy violations using mixed
casing, zero-width joiners, Cyrillic/Greek lookalike characters, or leetspeak.
Normalizing while preserving a character-level index map lets deterministic
rules match obfuscated text while reporting exact original transcript offsets.
"""

from __future__ import annotations

import re
import unicodedata

_ZERO_WIDTH_CHARS = frozenset("\u200b\u200c\u200d\ufeff\u2060")

_HOMOGLYPH_TO_ASCII: dict[str, str] = {
    "\u0430": "a",  # Cyrillic а
    "\u0410": "a",
    "\u0435": "e",  # Cyrillic е
    "\u0415": "e",
    "\u043e": "o",  # Cyrillic о
    "\u041e": "o",
    "\u0440": "p",  # Cyrillic р
    "\u0420": "p",
    "\u0441": "c",  # Cyrillic с
    "\u0421": "c",
    "\u0456": "i",  # Cyrillic і
    "\u0406": "i",
    "\u0445": "x",  # Cyrillic х
    "\u0425": "x",
    "\u0443": "y",  # Cyrillic у
    "\u043a": "k",  # Cyrillic к
    "\u041a": "k",
    "\u0442": "t",  # Cyrillic т
    "\u0422": "t",
    "\u043c": "m",  # Cyrillic м
    "\u041c": "m",
    "\u043d": "h",  # Cyrillic н
    "\u041d": "h",
    "\u0432": "b",  # Cyrillic в
    "\u0412": "b",
    "\u03b1": "a",  # Greek alpha
    "\u03bf": "o",  # Greek omicron
    "\u03b5": "e",  # Greek epsilon
}

_LEET_TO_ASCII: dict[str, str] = {
    "4": "a",
    "3": "e",
    "1": "i",
    "0": "o",
    "5": "s",
    "7": "t",
}

_WORD_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize_with_map(text: str, *, decode_leet: bool = False) -> tuple[str, list[int]]:
    """Normalize ``text`` to lowercase ASCII-canonical form with original index map.

    When ``decode_leet`` is True, leetspeak digits (4/3/1/0/5/7) are decoded only
    inside alphanumeric tokens that also contain at least one letter so pure
    numeric values (card numbers, amounts, percentages) are not altered.
    """
    out_chars: list[str] = []
    index_map: list[int] = []

    for orig_idx, ch in enumerate(text):
        if ch in _ZERO_WIDTH_CHARS:
            continue
        mapped = _HOMOGLYPH_TO_ASCII.get(ch)
        if mapped is None:
            mapped = unicodedata.normalize("NFKC", ch).lower()
        for mch in mapped:
            out_chars.append(mch)
            index_map.append(orig_idx)

    norm = "".join(out_chars)
    if not decode_leet or not norm:
        return norm, index_map

    # Decode leetspeak only in tokens mixing letters and digits (e.g. gu4r4nt33d).
    chars = list(norm)
    for match in _WORD_TOKEN_RE.finditer(norm):
        tok = match.group(0)
        if any("a" <= c <= "z" for c in tok) and any("0" <= c <= "9" for c in tok):
            for pos in range(match.start(), match.end()):
                if chars[pos] in _LEET_TO_ASCII:
                    chars[pos] = _LEET_TO_ASCII[chars[pos]]
    return "".join(chars), index_map


def map_span_to_original(index_map: list[int], norm_start: int, norm_end: int) -> tuple[int, int]:
    """Convert a slice ``[norm_start, norm_end)`` back to original string offsets."""
    if not index_map or norm_end <= norm_start:
        return 0, 0
    orig_start = index_map[norm_start]
    orig_end = index_map[norm_end - 1] + 1
    return orig_start, orig_end
