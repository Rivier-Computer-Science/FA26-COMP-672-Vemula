"""Word alignment and WER (own implementation, Levenshtein with backtrace)."""
import numpy as np


def align(ref, hyp):
    """Return a list of ops (tag, ref_word, hyp_word); tag in C, S, D, I."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), dtype=np.int32)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]),
                          d[i - 1, j] + 1,
                          d[i, j - 1] + 1)
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("C" if ref[i - 1] == hyp[j - 1] else "S", ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i, j] == d[i - 1, j] + 1:
            ops.append(("D", ref[i - 1], None))
            i -= 1
        else:
            ops.append(("I", None, hyp[j - 1]))
            j -= 1
    return ops[::-1]


def counts(ops):
    """(S, D, I) from an op list."""
    s = sum(o[0] == "S" for o in ops)
    d = sum(o[0] == "D" for o in ops)
    i = sum(o[0] == "I" for o in ops)
    return s, d, i


def wer_from_counts(total_errors, total_ref_words):
    """Corpus WER = total errors / total reference words (NOT a mean of per-utterance WERs)."""
    return total_errors / total_ref_words if total_ref_words else float("nan")
