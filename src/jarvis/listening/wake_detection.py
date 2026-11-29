"""Wake word and stop command detection logic."""

from typing import Iterator, List, Optional, Tuple
import difflib
import itertools
import re
import unicodedata

from ..debug import debug_log


# Scripts written without spaces between their words, besides the wide and
# halfwidth forms of East Asian text: Thai, Lao, Myanmar, Khmer and the Tai
# scripts, whose word ends Unicode's line breaking leaves to a dictionary.
_SOUTH_EAST_ASIAN_BLOCKS = (
    (0x0E00, 0x0EFF),   # Thai, Lao
    (0x1000, 0x109F),   # Myanmar
    (0x1780, 0x17FF),   # Khmer
    (0x1950, 0x1AAF),   # Tai Le, New Tai Lue, Khmer Symbols, Buginese, Tai Tham
    (0xA9E0, 0xA9FF),   # Myanmar Extended-B
    (0xAA60, 0xAADF),   # Myanmar Extended-A, Tai Viet
)


def _written_without_spaces(ch: str) -> bool:
    """Whether *ch* belongs to text that does not mark where its words end:
    Chinese characters, kana, Hangul (whose particles join the name before
    them) and the other wide and halfwidth forms of East Asian text, and the
    scripts of South-East Asia. The fullwidth forms ("２", "ｂ", "！") are not:
    each stands for a character of a script that writes its words apart,
    and a fullwidth letter or digit joins a word as that character does."""
    if unicodedata.east_asian_width(ch) in ("W", "H"):
        return True
    code = ord(ch)
    return any(low <= code <= high for low, high in _SOUTH_EAST_ASIAN_BLOCKS)


def _in_a_word(ch: str) -> bool:
    """Whether *ch* is part of a word in a script that writes its words
    apart: a letter, a digit, or a combining mark, which belongs to the
    letter before it."""
    if not (ch.isalnum() or unicodedata.category(ch).startswith("M")):
        return False
    return not _written_without_spaces(ch)


def _names(wake_word: str, aliases: List[str]) -> List[str]:
    """The names she answers to, longest first. An empty one names nothing."""
    names = {name.strip() for name in [wake_word, *aliases] if name and name.strip()}
    return sorted(names, key=len, reverse=True)


def _is_a_mark(ch: str) -> bool:
    """Whether *ch* is punctuation or a symbol, in any script."""
    return unicodedata.category(ch)[0] in ("P", "S")


def _without_end_marks(token: str) -> str:
    """*token* with the punctuation and symbols at either end taken off."""
    start, end = 0, len(token)
    while start < end and _is_a_mark(token[start]):
        start += 1
    while end > start and _is_a_mark(token[end - 1]):
        end -= 1
    return token[start:end]


def _occurrences(text: str, name: str) -> Iterator[Tuple[int, int]]:
    """Every (start, end) where *name* occurs in *text*, overlapping ones
    included, the words of a name of several words apart by any spacing."""
    pattern = r"\s+".join(re.escape(word) for word in name.split())
    for match in re.finditer(f"(?=({pattern}))", text):
        yield match.start(1), match.end(1)


def _stands_alone(text: str, start: int, end: int) -> bool:
    """Whether text[start:end] is whole words: neither end of it runs on
    into a letter of the word around it."""
    joined_before = start > 0 and _in_a_word(text[start - 1]) and _in_a_word(text[start])
    joined_after = end < len(text) and _in_a_word(text[end - 1]) and _in_a_word(text[end])
    return not (joined_before or joined_after)


def _her_names_in(text: str, wake_word: str, aliases: List[str]) -> Tuple[List[Tuple[int, int]], Optional[str]]:
    """Where the wake word or an alias stands as whole words of *text*, as
    (start, end) spans, and the first name found inside a longer word, if
    any."""
    spans: List[Tuple[int, int]] = []
    inside_a_word = None
    for name in _names(wake_word, aliases):
        for start, end in _occurrences(text, name):
            if _stands_alone(text, start, end):
                spans.append((start, end))
            elif inside_a_word is None:
                inside_a_word = name
    return spans, inside_a_word


def is_wake_word_detected(text_lower: str, wake_word: str, aliases: List[str], fuzzy_ratio: float = 0.78) -> bool:
    """
    Check if text contains wake word using exact and fuzzy matching.

    The wake word and each alias are names, found only as whole words of
    *text_lower*: never inside a longer word, whatever the alphabet. In a
    script written without spaces between words, nothing says where a word
    ends, so a name is found among the words around it.

    Args:
        text_lower: Lowercase text to check
        wake_word: Primary wake word
        aliases: List of wake word aliases
        fuzzy_ratio: Threshold for fuzzy matching (0.0-1.0)

    Returns:
        True if wake word detected
    """
    if not text_lower or not text_lower.strip():
        return False

    # Exact match: the wake word or an alias, as whole words
    spans, inside_a_word = _her_names_in(text_lower, wake_word, aliases)
    if spans:
        return True
    if inside_a_word is not None:
        debug_log(f"wake word: '{inside_a_word}' only inside a longer word, not her name: "
                  f"\"{text_lower}\"", "wake")

    # Close spellings: each token stripped of the punctuation and symbols at
    # its ends, weighed against every name. A token that was only marks is
    # nothing.
    names = _names(wake_word, aliases)
    try:
        heard_tokens = [token for token in (_without_end_marks(t) for t in text_lower.split()) if token]
        for token in heard_tokens:
            for name in names:
                ratio = difflib.SequenceMatcher(a=name, b=token).ratio()
                if ratio >= fuzzy_ratio:
                    debug_log(f"wake word fuzzy match: '{name}' ~ '{token}' (ratio: {ratio:.3f})", "wake")
                    return True
    except Exception:
        pass

    return False


def names_her(text_lower: str, wake_word: str, aliases: List[str]) -> bool:
    """Whether *text_lower* holds the wake word or an alias as whole words,
    spelled as configured: her name said, not a word close to it. The names
    the intent judge is shown as hers are these (`_normalize_aliases`)."""
    return bool(text_lower and _her_names_in(text_lower, wake_word, aliases)[0])


def _keeps_words_apart(text: str, start: int, end: int) -> bool:
    """Whether the words on either side of text[start:end], a stretch of
    names and spacing taken out, stay apart once it is gone: spacing stood
    between it and them, or both are words of a script that writes its
    words apart ("iphone贾维斯15"), which would run into one. The spacing
    between two names is neither."""
    if text[start].isspace() or text[end - 1].isspace():
        return True
    return 0 < start and end < len(text) and _in_a_word(text[start - 1]) and _in_a_word(text[end])


# The punctuation Unicode counts as ending a stretch of text, its
# Terminal_Punctuation property (PropList.txt, Unicode 17.0): the commas, full
# stops, question and exclamation marks, semicolons and colons of every script
# and width ("，", "、", "。", "।", "،"). The marks that open what follows ("¿",
# "¡", quotation marks, brackets) are not among them. Python's unicodedata
# carries no such property, so its ranges are written out here, and
# tests/test_wake_detection.py checks them against the regex module's copy.
_ENDS_TEXT = (
    "!,.:;?\u037e\u0387\u0589\u05c3\u060c\u061b\u061d-\u061f\u06d4"
    "\u0700-\u070a\u070c\u07f8\u07f9\u0830-\u0835\u0837-\u083e\u085e"
    "\u0964\u0965\u0e5a\u0e5b\u0f08\u0f0d-\u0f12\u104a\u104b"
    "\u1361-\u1368\u166e\u16eb-\u16ed\u1735\u1736\u17d4-\u17d6\u17da"
    "\u1802-\u1805\u1808\u1809\u1944\u1945\u1aa8-\u1aab\u1b4e\u1b4f"
    "\u1b5a\u1b5b\u1b5d-\u1b5f\u1b7d-\u1b7f\u1c3b-\u1c3f\u1c7e\u1c7f"
    "\u2024\u203c\u203d\u2047-\u2049\u2cf9-\u2cfb\u2e2e\u2e3c\u2e41"
    "\u2e4c\u2e4e\u2e4f\u2e53\u2e54\u3001\u3002\ua4fe\ua4ff"
    "\ua60d-\ua60f\ua6f3-\ua6f7\ua876\ua877\ua8ce\ua8cf\ua92f"
    "\ua9c7-\ua9c9\uaa5d-\uaa5f\uaadf\uaaf0\uaaf1\uabeb\ufe12"
    "\ufe15\ufe16\ufe50-\ufe52\ufe54-\ufe57\uff01\uff0c\uff0e"
    "\uff1a\uff1b\uff1f\uff61\uff64\U0001039f\U000103d0\U00010857"
    "\U0001091f\U00010a56\U00010a57\U00010af0-\U00010af5"
    "\U00010b3a-\U00010b3f\U00010b99-\U00010b9c\U00010f55-\U00010f59"
    "\U00010f86-\U00010f89\U00011047-\U0001104d\U000110be-\U000110c1"
    "\U00011141-\U00011143\U000111c5\U000111c6\U000111cd"
    "\U000111de\U000111df\U00011238-\U0001123c\U000112a9"
    "\U000113d4\U000113d5\U0001144b-\U0001144d\U0001145a\U0001145b"
    "\U000115c2-\U000115c5\U000115c9-\U000115d7\U00011641\U00011642"
    "\U0001173c-\U0001173e\U00011944\U00011946\U00011a42\U00011a43"
    "\U00011a9b\U00011a9c\U00011aa1\U00011aa2\U00011c41-\U00011c43"
    "\U00011c71\U00011ef7\U00011ef8\U00011f43\U00011f44"
    "\U00012470-\U00012474\U00016a6e\U00016a6f\U00016af5"
    "\U00016b37-\U00016b39\U00016b44\U00016d6e\U00016d6f"
    "\U00016e97\U00016e98\U0001bc9f\U0001da87-\U0001da8a"
)
_MARKS_AND_SPACING_AT_THE_START = re.compile("^[\\s" + _ENDS_TEXT + "]+")


def extract_query_after_wake(text_lower: str, wake_word: str, aliases: List[str]) -> str:
    """
    Extract the query portion after removing wake word.

    Removes the words where the wake word or an alias stands as whole
    words, as `is_wake_word_detected` finds them, with the spacing around
    each; every other word is kept as it was heard, one holding a name
    inside it included. Where the names taken out leave the words on
    either side apart (`_keeps_words_apart`), one space stands between
    them; where not, as in text without spaces, they join. The marks that
    end a stretch of text (`_ENDS_TEXT`), left at the start once the names
    are gone, are dropped with the spacing among them.

    Args:
        text_lower: Lowercase text containing wake word
        wake_word: Primary wake word
        aliases: List of wake word aliases

    Returns:
        Query text with wake word removed
    """
    if not text_lower:
        return ""

    spans, _ = _her_names_in(text_lower, wake_word, aliases)
    in_a_name = [False] * len(text_lower)
    for start, end in spans:
        in_a_name[start:end] = [True] * (end - start)

    # Each stretch of names and the spacing around them goes as one,
    # overlapping names included ("jarvis" inside the alias "hey jarvis
    # please").
    pieces: List[str] = []
    for names_or_spacing, run in itertools.groupby(
            range(len(text_lower)), key=lambda i: in_a_name[i] or text_lower[i].isspace()):
        indices = list(run)
        start, end = indices[0], indices[-1] + 1
        if names_or_spacing and any(in_a_name[i] for i in indices):
            pieces.append(" " if _keeps_words_apart(text_lower, start, end) else "")
        else:
            pieces.append(text_lower[start:end])
    fragment = "".join(pieces)

    # The marks that ended her name ("贾维斯，…", "jarvis. …") have nothing
    # left to end; a mark that opens what follows ("¿", "«") stays with it.
    fragment = _MARKS_AND_SPACING_AT_THE_START.sub("", fragment).strip()

    return fragment


def is_stop_command(text_lower: str, stop_commands: List[str], fuzzy_ratio: float = 0.8) -> bool:
    """
    Check if text contains a stop command.
    
    Args:
        text_lower: Lowercase text to check
        stop_commands: List of stop command phrases
        fuzzy_ratio: Threshold for fuzzy matching short inputs
    
    Returns:
        True if stop command detected
    """
    if not text_lower or not text_lower.strip():
        return False
    
    # Check for exact matches
    detected_commands = []
    for cmd in stop_commands:
        if cmd in text_lower:
            detected_commands.append(cmd)
    
    # Check fuzzy matches for short inputs (2 words or less)
    if len(text_lower.split()) <= 2:
        try:
            for word in text_lower.split():
                for cmd in stop_commands:
                    ratio = difflib.SequenceMatcher(a=cmd, b=word).ratio()
                    if ratio >= fuzzy_ratio:
                        detected_commands.append(f"{cmd}~{word}")
        except Exception:
            pass
    
    if detected_commands:
        debug_log(f"stop command detected: {detected_commands[0]} in '{text_lower}'", "voice")
        return True
    
    return False
