"""Characters that show nothing of themselves.

Third-party text a tool hands to a model (an invitation's title, a
commit's title) can carry words its reader never sees: a reversed run, a
zero-width mark, text written in tag characters or in the variation
selectors after an emoji. Taken out before the text is returned, what the
model reads is what a person looking at the same text would see.
"""

from __future__ import annotations

import unicodedata

# Formatting (a reversed run, a zero-width mark, the tag characters),
# private use and surrogates.
_HIDDEN_CATEGORIES = frozenset({"Cf", "Co", "Cs"})
# And those of other categories that show nothing either: the variation
# selectors (what text hidden in an emoji is written with), the combining
# grapheme joiner, the Khmer and Mongolian invisible marks, the Hangul
# fillers and the blank braille pattern. Unicode's default-ignorable set,
# beside the categories above, and one blank symbol.
_HIDDEN_RANGES = (
    (0x034F, 0x034F), (0x115F, 0x1160), (0x17B4, 0x17B5), (0x180B, 0x180F),
    (0x2800, 0x2800), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFFA0, 0xFFA0),
    (0xE0000, 0xE0FFF),
)


def shows_nothing(ch: str) -> bool:
    """Whether `ch` is a character that shows nothing of itself."""
    code = ord(ch)
    return (
        unicodedata.category(ch) in _HIDDEN_CATEGORIES
        or any(low <= code <= high for low, high in _HIDDEN_RANGES)
    )


def without_invisible(text: str) -> str:
    """`text` with every character that shows nothing of itself taken out."""
    return "".join(ch for ch in text if not shows_nothing(ch))
