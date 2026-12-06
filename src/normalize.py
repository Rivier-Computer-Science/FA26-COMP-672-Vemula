"""Text normalization applied to BOTH reference and hypothesis before scoring (own implementation).

LibriSpeech references are upper-case, unpunctuated, with numbers spelled out.
Whisper emits mixed case, punctuation, digits and abbreviations. Normalization decides
what counts as an error, so these rules are chosen on dev-clean and then FROZEN.
"""
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
         "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
        "nine": "ninth", "twelve": "twelfth"}
_ABBREV = {"mr": "mister", "mrs": "missus", "dr": "doctor", "st": "saint", "&": "and"}


def int_to_words(n):
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    if n < 1000:
        r = n % 100
        return _ONES[n // 100] + " hundred" + ("" if r == 0 else " " + int_to_words(r))
    for size, name in ((10 ** 9, "billion"), (10 ** 6, "million"), (1000, "thousand")):
        if n >= size:
            r = n % size
            return int_to_words(n // size) + " " + name + ("" if r == 0 else " " + int_to_words(r))
    return n  # unreachable


def _year_to_words(n):
    hi, lo = divmod(n, 100)
    if lo == 0:
        return int_to_words(hi) + " hundred"
    return int_to_words(hi) + " " + ("oh " + _ONES[lo] if lo < 10 else int_to_words(lo))


def _number_to_words(s):
    n = int(s)
    if n >= 10 ** 12:   # very long digit strings: read digit by digit
        return " ".join(_ONES[int(c)] for c in s)
    if len(s) == 4 and 1100 <= n <= 1999:   # year-style reading, e.g. 1850 -> eighteen fifty
        return _year_to_words(n)
    return int_to_words(n)


def _ordinal(words):
    parts = words.split()
    last = parts[-1]
    if last in _ORD:
        parts[-1] = _ORD[last]
    elif last.endswith("y"):
        parts[-1] = last[:-1] + "ieth"
    else:
        parts[-1] = last + "th"
    return " ".join(parts)


def normalize(text, expand_numbers=True):
    """Return a list of normalized word tokens."""
    t = text.lower()
    t = t.replace("%", " percent ").replace("&", " and ")
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)                          # 1,000 -> 1000
    t = re.sub(r"\b(\d+)(st|nd|rd|th)\b",
               lambda m: " " + _ordinal(_number_to_words(m.group(1))) + " ", t)
    t = re.sub(r"\b(\d+)\.(\d+)\b",
               lambda m: " " + _number_to_words(m.group(1)) + " point "
               + " ".join(_ONES[int(c)] for c in m.group(2)) + " ", t)
    if expand_numbers:
        t = re.sub(r"\d+", lambda m: " " + str(_number_to_words(m.group(0))) + " ", t)
    t = re.sub(r"[-\u2010-\u2015]", " ", t)                           # hyphens/dashes split words
    t = re.sub(r"[^a-z' ]", " ", t)                                   # drop punctuation, keep apostrophes
    tokens = [w.strip("'") for w in t.split()]
    tokens = [_ABBREV.get(w, w) for w in tokens if w.strip("'")]
    return tokens


def minimal(text):
    """Baseline for the diagnostic: lowercase + whitespace split only."""
    return text.lower().split()
