"""Operational definitions of word categories (fixed before test results are seen).

Priority order: number > function > long_rare > other_content.
  number        : a fixed set of spelled-out number words
  function      : a fixed stop-word list (written out below)
  long_rare     : not number/function and (>= LONG_WORD_CHARS letters OR dev-clean frequency <= RARE_MAX_FREQ)
  other_content : everything else
Insertions have no reference word, so they are reported as a separate total.
"""
from .config import LONG_WORD_CHARS, RARE_MAX_FREQ

CATEGORIES = ["function", "number", "long_rare", "other_content"]

NUMBER_WORDS = set((
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
    "hundred thousand million billion first second third fourth fifth sixth seventh eighth ninth tenth").split())

FUNCTION_WORDS = set((
    "a about above after again all am an and any are as at be because been before being below between both "
    "but by can could did do does doing down during each few for from further had has have having he her here "
    "hers herself him himself his how i if in into is it its itself just me more most my myself no nor not now "
    "of off on once only or other our ours ourselves out over own same she should so some such than that the "
    "their theirs them themselves then there these they this those through to too under until up very was we "
    "were what when where which while who whom why will with would you your yours yourself yourselves shall may "
    "might must upon unto thou thee thy thine hath doth").split())


def categorize(word, freq):
    if word in NUMBER_WORDS:
        return "number"
    if word in FUNCTION_WORDS:
        return "function"
    if len(word) >= LONG_WORD_CHARS or freq.get(word, 0) <= RARE_MAX_FREQ:
        return "long_rare"
    return "other_content"
