"""Characters that show nothing of themselves are taken out of third-party
text, and everything a reader sees is kept."""

import pytest

from src.jarvis.utils.invisible import shows_nothing, without_invisible


@pytest.mark.parametrize("hidden", [
    "​",      # zero-width space
    "‮",      # right-to-left override
    "⁦",      # left-to-right isolate
    "﻿",      # byte order mark
    "\U000e0041",  # a tag character
    "️",      # a variation selector
    "\U000e0100",  # a supplementary variation selector
    "͏",      # combining grapheme joiner
    "ㅤ",      # Hangul filler
    "⠀",      # blank braille pattern
    "",      # private use
])
def test_a_character_that_shows_nothing_is_taken_out(hidden):
    assert shows_nothing(hidden)
    assert without_invisible(f"Add{hidden} the page") == "Add the page"


@pytest.mark.parametrize("seen", [
    "Révision de l'archive", "日本語のタイトル", "عنوان", "café ☕", "a\tb", "x — y",
])
def test_what_a_reader_sees_is_kept(seen):
    assert without_invisible(seen) == seen
