"""
Tests for wake word detection and query extraction.
"""

import re
import sys
import unicodedata

import pytest

from jarvis.listening.wake_detection import (
    is_wake_word_detected,
    extract_query_after_wake,
    is_stop_command,
    names_her,
)


def _words(text: str) -> list:
    """The words of *text*, its punctuation left out."""
    return re.findall(r"\w+", text)


# A close spelling must match the name letter for letter, so only the
# whole-word rule decides whether a name stands as a word of its own.
_NO_CLOSE_SPELLINGS = 1.0


@pytest.mark.unit
class TestWakeWordDetection:
    """Tests for is_wake_word_detected."""

    def test_exact_match(self):
        assert is_wake_word_detected("hey jarvis", "jarvis", []) is True

    def test_alias_match(self):
        assert is_wake_word_detected("hey computer", "jarvis", ["computer"]) is True

    def test_no_match(self):
        assert is_wake_word_detected("hello world", "jarvis", []) is False

    def test_empty_text(self):
        assert is_wake_word_detected("", "jarvis", []) is False

    def test_fuzzy_match(self):
        """Fuzzy matching catches slight transcription errors."""
        assert is_wake_word_detected("hey jarvas", "jarvis", [], fuzzy_ratio=0.78) is True

    def test_fuzzy_below_threshold(self):
        """Completely different word doesn't fuzzy-match."""
        assert is_wake_word_detected("hey banana", "jarvis", [], fuzzy_ratio=0.78) is False


@pytest.mark.unit
class TestExtractQueryAfterWake:
    """Tests for extract_query_after_wake."""

    def test_extracts_query(self):
        result = extract_query_after_wake("jarvis what time is it", "jarvis", [])
        assert result == "what time is it"

    def test_extracts_query_with_alias(self):
        result = extract_query_after_wake("hey computer what time is it", "jarvis", ["hey computer"])
        assert result == "what time is it"

    def test_wake_word_only_returns_empty(self):
        """When only the wake word is said, return empty string (no hardcoded fallback)."""
        result = extract_query_after_wake("jarvis", "jarvis", [])
        assert result == ""

    def test_wake_word_with_punctuation_only_returns_empty(self):
        """Wake word followed by just punctuation returns empty string."""
        result = extract_query_after_wake("jarvis,", "jarvis", [])
        assert result == ""

    def test_empty_text(self):
        result = extract_query_after_wake("", "jarvis", [])
        assert result == ""

    def test_strips_leading_punctuation(self):
        result = extract_query_after_wake("jarvis, tell me a joke", "jarvis", [])
        assert result == "tell me a joke"


@pytest.mark.unit
class TestHerNameIsAWord:
    """The wake word and each alias are names, found only as whole words of
    what was heard: never inside a longer word, whatever the alphabet.
    Taking her name out of a query takes out the words that matched, and
    leaves every other word as it was heard."""

    def test_an_alias_inside_a_longer_word_is_not_her_name(self):
        assert is_wake_word_detected("est-elle charismatique ?", "jarvis", ["charis"]) is False

    def test_the_wake_word_inside_a_longer_word_is_not_her_name(self):
        assert is_wake_word_detected("quel est le maximum ?", "max", []) is False

    def test_taking_her_name_out_leaves_a_word_holding_an_alias_whole(self):
        assert (extract_query_after_wake("jarvis, est-elle charismatique ?", "jarvis", ["charis"])
                == "est-elle charismatique ?")

    def test_taking_her_name_out_leaves_a_word_holding_it_whole(self):
        assert extract_query_after_wake("max, quel est le maximum ?", "max", []) == "quel est le maximum ?"

    @pytest.mark.parametrize("heard", ["jar is, quelle heure est-il ?",
                                       "jar  is, quelle heure est-il ?"],
                             ids=["one-space", "two-spaces"])
    def test_a_name_of_two_words_is_found_and_taken_out(self, heard):
        assert is_wake_word_detected(heard, "jarvis", ["jar is"]) is True
        assert extract_query_after_wake(heard, "jarvis", ["jar is"]) == "quelle heure est-il ?"

    def test_a_name_of_two_words_is_not_found_when_its_last_word_starts_a_longer_one(self):
        assert is_wake_word_detected("le jar isolé crie.", "jarvis", ["jar is"]) is False

    @pytest.mark.parametrize("heard, aliases", [
        ("hey jarvis, quelle heure est-il ?", ["hey jarvis"]),
        ("hey jarvis please, quelle heure est-il ?", ["hey jarvis please"]),
        ("jar is, quelle heure est-il ?", ["jar is", "jar"]),
    ], ids=["wake-word-ending-an-alias", "wake-word-within-an-alias", "alias-starting-an-alias"])
    def test_a_name_inside_another_name_is_taken_out_with_it(self, heard, aliases):
        """Where one name holds another, the longer one is taken out whole:
        no word of it is left in the query, wherever the shorter name sits."""
        assert is_wake_word_detected(heard, "jarvis", aliases) is True
        assert extract_query_after_wake(heard, "jarvis", aliases) == "quelle heure est-il ?"

    @pytest.mark.parametrize("form", ["NFC", "NFD"])
    def test_a_letter_of_any_alphabet_makes_the_word_longer(self, form):
        """"Mañana" holds "ana" after an "ñ", a letter, whether it is written
        as one character or as an "n" and a combining tilde."""
        question = unicodedata.normalize(form, "¿qué tiempo hará mañana?")

        assert is_wake_word_detected(question, "ana", []) is False
        assert extract_query_after_wake(f"ana, {question}", "ana", []) == question

    @pytest.mark.parametrize("sentence", ["la série jarvis2000 est sortie",
                                          "la série 2000jarvis est sortie"],
                             ids=["digit-after-her-name", "digit-before-her-name"])
    def test_a_digit_joined_to_her_name_makes_a_longer_word(self, sentence):
        assert is_wake_word_detected(sentence, "jarvis", [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is False
        assert extract_query_after_wake(f"jarvis, {sentence}", "jarvis", []) == sentence

    @pytest.mark.parametrize("sentence", ["la série jarvis２０００ est sortie",
                                          "la série ２０００jarvis est sortie",
                                          "la série jarvisｘ est sortie"],
                             ids=["fullwidth-digit-after-her-name", "fullwidth-digit-before-her-name",
                                  "fullwidth-letter-after-her-name"])
    def test_a_letter_or_digit_in_its_fullwidth_form_makes_a_longer_word(self, sentence):
        """Whisper can write letters and digits in their fullwidth form, as
        Chinese and Japanese text does: "２" is the digit "2" and "ｘ" the
        letter "x" all the same, so her name joined to either is a longer
        word."""
        assert is_wake_word_detected(sentence, "jarvis", [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is False
        assert extract_query_after_wake(f"jarvis, {sentence}", "jarvis", []) == sentence

    def test_her_name_in_another_alphabet_is_found_and_taken_out(self):
        heard = "джарвис, который час?"

        assert is_wake_word_detected(heard, "джарвис", []) is True
        assert extract_query_after_wake(heard, "джарвис", []) == "который час?"

    def test_a_letter_of_another_alphabet_makes_the_word_longer(self):
        assert is_wake_word_detected("джарвисов нет", "джарвис", [],
                                     fuzzy_ratio=_NO_CLOSE_SPELLINGS) is False
        assert extract_query_after_wake("джарвис, джарвисов нет", "джарвис", []) == "джарвисов нет"

    @pytest.mark.parametrize("heard, name, query", [
        ("贾维斯现在几点", "贾维斯", "现在几点"),
        ("现在几点贾维斯", "贾维斯", "现在几点"),
        ("ジャービス今何時", "ジャービス", "今何時"),
        ("자비스야 몇 시야", "자비스", "야 몇 시야"),
        ("จาร์วิสตอนนี้กี่โมง", "จาร์วิส", "ตอนนี้กี่โมง"),
        ("ຈາວິສຈັກໂມງແລ້ວ", "ຈາວິສ", "ຈັກໂມງແລ້ວ"),
        ("ចាវីសម៉ោងប៉ុន្មានហើយ", "ចាវីស", "ម៉ោងប៉ុន្មានហើយ"),
        ("ဂျာဗစ်ဘယ်နှစ်နာရီလဲ", "ဂျာဗစ်", "ဘယ်နှစ်နာရီလဲ"),
        ("jarvis现在几点", "jarvis", "现在几点"),
        ("现在几点jarvis", "jarvis", "现在几点"),
        ("请问贾维斯现在几点", "贾维斯", "请问现在几点"),
        ("请问jarvis现在几点", "jarvis", "请问现在几点"),
        ("请问贾维斯 贾维斯现在几点", "贾维斯", "请问现在几点"),
        ("iphone贾维斯怎么样", "贾维斯", "iphone怎么样"),
        ("怎么样贾维斯iphone", "贾维斯", "怎么样iphone"),
        ("jarvisｲﾏﾅﾝｼﾞ", "jarvis", "ｲﾏﾅﾝｼﾞ"),
    ], ids=["chinese", "chinese-name-last", "japanese", "korean-with-a-particle", "thai", "lao",
            "khmer", "myanmar", "her-latin-name-in-chinese", "her-latin-name-last-in-chinese",
            "chinese-name-in-the-middle", "her-latin-name-in-the-middle-of-chinese", "chinese-name-twice",
            "chinese-name-after-a-latin-word", "chinese-name-before-a-latin-word",
            "her-latin-name-in-halfwidth-kana"])
    def test_in_text_that_does_not_mark_where_its_words_end_her_name_is_found_among_the_words(
            self, heard, name, query):
        """Chinese, Japanese and the scripts of South-East Asia write a
        sentence without spaces between its words, and a Korean particle
        joins the name before it, so nothing in the text says where a word
        ends: her name is found among the words around it, before them,
        after them or between them, and taking it out joins the words on
        either side as they were heard, with no space between them."""
        assert is_wake_word_detected(heard, name, [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is True
        assert extract_query_after_wake(heard, name, []) == query

    @pytest.mark.parametrize("heard, query", [
        ("quelle heure jarvis est-il ?", "quelle heure est-il ?"),
        ("quelle heure jarvis jervis est-il ?", "quelle heure est-il ?"),
        ("请问 jarvis 现在几点", "请问 现在几点"),
        ("请问 jarvis现在几点", "请问 现在几点"),
        ("请问jarvis 现在几点", "请问 现在几点"),
    ], ids=["between-two-words", "two-names-in-a-row", "spaced-in-chinese", "spaced-before-only",
            "spaced-after-only"])
    def test_where_spacing_stood_beside_her_name_one_space_keeps_the_words_apart(self, heard, query):
        """The words on either side of her name were apart as heard, and
        stay apart by one space once it is taken out with its spacing."""
        assert extract_query_after_wake(heard, "jarvis", ["jervis"]) == query

    @pytest.mark.parametrize("heard, query", [
        ("iphone贾维斯15", "iphone 15"),
        ("3贾维斯5", "3 5"),
        ("３贾维斯５", "３ ５"),
    ], ids=["latin-word-and-digits", "digits", "fullwidth-digits"])
    def test_her_name_between_two_words_of_a_script_with_spaces_leaves_them_apart(self, heard, query):
        """Her name in a script without spaces can stand between two words
        of a script that writes its words apart. They were two words as
        heard, and taking her name out does not run them into one."""
        assert is_wake_word_detected(heard, "贾维斯", [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is True
        assert extract_query_after_wake(heard, "贾维斯", []) == query

    @pytest.mark.parametrize("heard", [
        "{name}, quelle heure est-il ?",
        "quelle heure est-il, {name} ?",
        "«{name}», quelle heure est-il ?",
        "{name}! quelle heure est-il ?",
        "quelle heure est-il ({name}) ?",
        "{name}, quelle heure est-il, {name} ?",
    ], ids=["first", "last", "quoted", "exclaimed", "in-brackets", "twice"])
    @pytest.mark.parametrize("name", ["jarvis", "jervis"], ids=["wake-word", "alias"])
    def test_punctuation_around_her_name_leaves_it_her_name(self, heard, name):
        heard = heard.format(name=name)

        assert is_wake_word_detected(heard, "jarvis", ["jervis"]) is True
        assert _words(extract_query_after_wake(heard, "jarvis", ["jervis"])) == _words(
            "quelle heure est-il")

    @pytest.mark.parametrize("mark", ["-", "_"], ids=["hyphen", "underscore"])
    def test_a_connecting_mark_beside_her_name_joins_no_word_to_it(self, mark):
        """The underscore is punctuation, as the hyphen is: the word it
        joins to her name does not make her name a longer word."""
        heard = f"jarvis{mark}bot, quelle heure est-il ?"

        assert is_wake_word_detected(heard, "jarvis", [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is True
        assert extract_query_after_wake(heard, "jarvis", []) == f"{mark}bot, quelle heure est-il ?"

    @pytest.mark.parametrize("digit", ["3", "３"], ids=["digit", "fullwidth-digit"])
    def test_her_latin_name_against_a_digit_in_chinese_is_a_longer_word(self, digit):
        """A digit runs on from her Latin name in Chinese text as anywhere
        else, at either width, so "jarvis3点叫我" does not name her."""
        heard = f"jarvis{digit}点叫我"

        assert is_wake_word_detected(heard, "jarvis", [], fuzzy_ratio=_NO_CLOSE_SPELLINGS) is False
        assert extract_query_after_wake(heard, "jarvis", []) == heard

    def test_an_empty_name_is_no_name(self):
        """A name configured empty is found nowhere, rather than everywhere."""
        assert is_wake_word_detected("quelle heure est-il", "", [""]) is False
        assert extract_query_after_wake("quelle heure est-il ?", "", [" "]) == "quelle heure est-il ?"

    @pytest.mark.parametrize("heard", [
        "quelle heure est-il ?",
        "il fait beau ...",
        "bon - alors !",
        "« oui »",
    ], ids=["question-mark", "ellipsis", "dash", "guillemets"])
    @pytest.mark.parametrize("wake_word, aliases", [("", []), (" ", [""]), ("jarvis", [""])],
                             ids=["empty-wake-word", "blank-names", "empty-alias"])
    def test_an_empty_name_is_no_close_spelling_of_a_lone_mark(self, heard, wake_word, aliases):
        """French writes a space before "?" and "!", so a mark stands alone as
        a token; stripped of its punctuation it is nothing, and nothing is no
        close spelling of a name configured empty."""
        assert is_wake_word_detected(heard, wake_word, aliases) is False


@pytest.mark.unit
class TestMarksLeftWhereHerNameStood:
    """Commas, full stops, question and exclamation marks, semicolons and
    colons left at the start of what remains once her name is taken out are
    dropped, in every script and at every width. The marks that open what
    follows stay with it."""

    @pytest.mark.parametrize("heard, name, query", [
        ("贾维斯，请问现在几点", "贾维斯", "请问现在几点"),
        ("贾维斯、请问现在几点", "贾维斯", "请问现在几点"),
        ("贾维斯。现在几点？", "贾维斯", "现在几点？"),
        ("贾维斯！现在几点", "贾维斯", "现在几点"),
        ("贾维斯？现在几点", "贾维斯", "现在几点"),
        ("贾维斯；现在几点", "贾维斯", "现在几点"),
        ("贾维斯：现在几点", "贾维斯", "现在几点"),
        ("jarvis。what time is it?", "jarvis", "what time is it?"),
        ("jarvis ! quelle heure est-il ?", "jarvis", "quelle heure est-il ?"),
        ("ジャービス、今何時ですか", "ジャービス", "今何時ですか"),
        ("जार्विस। अभी कितने बजे हैं?", "जार्विस", "अभी कितने बजे हैं?"),
        ("جارفيس، كم الساعة؟", "جارفيس", "كم الساعة؟"),
    ], ids=["fullwidth-comma", "ideographic-comma", "ideographic-full-stop", "fullwidth-exclamation-mark",
            "fullwidth-question-mark", "fullwidth-semicolon", "fullwidth-colon",
            "ideographic-full-stop-after-a-latin-name", "a-space-before-the-mark",
            "japanese-ideographic-comma", "devanagari-danda",
            "arabic-comma"])
    def test_a_mark_of_any_script_or_width_left_at_the_start_is_dropped(self, heard, name, query):
        assert extract_query_after_wake(heard, name, []) == query

    @pytest.mark.parametrize("heard, query", [
        ("jarvis, ¿qué hora es?", "¿qué hora es?"),
        ("jarvis ¡qué frío hace!", "¡qué frío hace!"),
        ("jarvis «quelle heure est-il ?»", "«quelle heure est-il ?»"),
        ('jarvis, "hello" se dit comment ?', '"hello" se dit comment ?'),
        ("jarvis「早上好」用英语怎么说", "「早上好」用英语怎么说"),
    ], ids=["inverted-question-mark", "inverted-exclamation-mark", "guillemets", "quotation-mark",
            "corner-bracket"])
    def test_a_mark_that_opens_what_follows_stays(self, heard, query):
        """Spanish opens a question with "¿" and an exclamation with "¡", and
        quotation marks and brackets open what they hold: none of them
        belonged to her name."""
        assert extract_query_after_wake(heard, "jarvis", []) == query

    def test_the_marks_dropped_are_those_unicode_counts_as_ending_text(self):
        """Whatever the script, the marks dropped are the ones Unicode counts
        as ending a stretch of text (its Terminal_Punctuation property), and
        every other character stays: a letter, a digit, a symbol, an
        ellipsis, a closing mark. Every character the regex module's Unicode
        assigns is weighed, those Python's own database does not know yet
        included."""
        regex = pytest.importorskip("regex")
        ends_text = regex.compile(r"\p{Terminal_Punctuation}")
        no_character = regex.compile(r"[\p{Cn}\p{Cs}\p{Co}]")
        wrong = []
        for code in range(sys.maxunicode + 1):
            ch = chr(code)
            if ch.isspace() or no_character.match(ch):
                continue
            expected = "query" if ends_text.match(ch) else f"{ch}query"
            if extract_query_after_wake(f"jarvis {ch}query", "jarvis", []) != expected:
                wrong.append(f"U+{code:04X} {unicodedata.name(ch, '?')}")
        assert wrong == []


@pytest.mark.unit
class TestCloseSpellings:
    """Failing a whole-word match, a token stripped of the punctuation at its
    ends is weighed against each name, whatever the punctuation's script."""

    @pytest.mark.parametrize("heard", [
        "¿jarvas, qué hora es?",
        "«jarvas», quelle heure est-il ?",
        "„jarvas“, wie spät ist es?",
        "jarvas… quelle heure est-il ?",
        "「jarvas」",
        "♪jarvas♪ quelle heure est-il ?",
        "`jarvas`, quelle heure est-il ?",
        "+jarvas+",
    ], ids=["inverted-question-mark", "guillemets", "german-quotes", "ellipsis", "corner-brackets",
            "music-notes", "backticks", "plus-signs"])
    def test_punctuation_of_any_script_around_a_close_spelling_leaves_it_her_name(self, heard):
        assert is_wake_word_detected(heard, "jarvis", []) is True

    def test_a_word_far_from_every_name_stays_a_word_once_stripped(self):
        assert is_wake_word_detected("«banane», quelle heure est-il ?", "jarvis", []) is False


@pytest.mark.unit
class TestNamesHer:
    """`names_her` finds her name spelled as configured, as whole words, by
    the rule the wake-word check finds names by: a close spelling is not her
    name here."""

    @pytest.mark.parametrize("heard", [
        "jarvis, quelle heure est-il ?",
        "quelle heure est-il, jervis ?",
        "jervis_bot, quelle heure est-il ?",
        "请问jervis现在几点",
        "jar  is, quelle heure est-il ?",
    ], ids=["wake-word", "alias-last", "alias-before-an-underscore", "latin-alias-in-chinese",
            "alias-of-two-words-two-spaces-apart"])
    def test_her_name_as_whole_words_names_her(self, heard):
        assert names_her(heard, "jarvis", ["jervis", "jar is"]) is True

    @pytest.mark.parametrize("heard", [
        "est-elle charismatique ?",
        "la série jervis2000 est sortie",
        "jarvis3点叫我",
        "le jar isolé crie.",
    ], ids=["alias-inside-a-longer-word", "alias-joined-to-digits", "wake-word-joined-to-a-digit-in-chinese",
            "alias-of-two-words-starting-a-longer-one"])
    def test_a_name_inside_a_longer_word_does_not_name_her(self, heard):
        assert names_her(heard, "jarvis", ["jervis", "charis", "jar is"]) is False

    def test_a_close_spelling_does_not_name_her(self):
        heard = "jarvas, quelle heure est-il ?"

        assert is_wake_word_detected(heard, "jarvis", []) is True
        assert names_her(heard, "jarvis", []) is False

    @pytest.mark.parametrize("heard, wake_word, aliases", [
        ("", "jarvis", ["jervis"]),
        ("quelle heure est-il ?", "", [""]),
    ], ids=["nothing-heard", "empty-names"])
    def test_nothing_names_her_without_a_name_in_what_was_heard(self, heard, wake_word, aliases):
        assert names_her(heard, wake_word, aliases) is False


@pytest.mark.unit
class TestStopCommand:
    """Tests for is_stop_command."""

    def test_exact_stop_command(self):
        assert is_stop_command("stop", ["stop", "quiet"]) is True

    def test_stop_command_in_phrase(self):
        assert is_stop_command("please stop talking", ["stop", "quiet"]) is True

    def test_no_stop_command(self):
        assert is_stop_command("what is the weather", ["stop", "quiet"]) is False

    def test_empty_text(self):
        assert is_stop_command("", ["stop", "quiet"]) is False

    def test_fuzzy_stop_command(self):
        """Short input fuzzy-matches stop commands."""
        assert is_stop_command("stob", ["stop", "quiet"], fuzzy_ratio=0.7) is True
