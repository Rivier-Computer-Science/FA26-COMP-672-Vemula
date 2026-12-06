"""Scoring of saved predictions, bootstrap tables, word-category analysis, failure analysis."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config
from .categories import CATEGORIES, categorize
from .normalize import minimal, normalize
from .score import align, counts
from .stats import bootstrap_rate_ci, paired_bootstrap_diff


def load_predictions(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def score_all(preds, mode="full"):
    """key (noise, snr, seed, utt) -> (ops, n_ref_words).  mode: 'full' (my rules) or 'minimal'."""
    f = normalize if mode == "full" else minimal
    out = {}
    for p in preds:
        ref, hyp = f(p["ref"]), f(p["hyp"])
        if not ref:
            continue
        out[(p["noise"], p["snr"], p["seed"], p["utt_id"])] = (align(ref, hyp), len(ref))
    return out


def _conditions(preds):
    noisy = sorted({(p["noise"], p["snr"]) for p in preds if p["noise"] != "clean"},
                   key=lambda c: (c[0], -c[1]))
    return [("clean", None)] + noisy


def _seeds(preds, noise, snr):
    return sorted({p["seed"] for p in preds if p["noise"] == noise and p["snr"] == snr})


def per_utt_arrays(scored, preds, noise, snr, utts, freq):
    """Per-utterance (seed-averaged) error counts and reference counts, overall and per category."""
    seeds = _seeds(preds, noise, snr)
    n = np.zeros(len(utts)); err = np.zeros(len(utts))
    S = np.zeros(len(utts)); D = np.zeros(len(utts)); I = np.zeros(len(utts))
    cat_err = {c: np.zeros(len(utts)) for c in CATEGORIES}
    cat_n = {c: np.zeros(len(utts)) for c in CATEGORIES}
    for ui, u in enumerate(utts):
        for s in seeds:
            ops, nref = scored[(noise, snr, s, u)]
            n[ui] = nref
            for tag, r, _h in ops:
                if tag == "S": S[ui] += 1 / len(seeds)
                elif tag == "D": D[ui] += 1 / len(seeds)
                elif tag == "I": I[ui] += 1 / len(seeds)
                if tag != "I":
                    c = categorize(r, freq)
                    cat_n[c][ui] += 1 / len(seeds)
                    if tag != "C":
                        cat_err[c][ui] += 1 / len(seeds)
        err[ui] = S[ui] + D[ui] + I[ui]
    return dict(n=n, err=err, S=S, D=D, I=I, cat_err=cat_err, cat_n=cat_n, seeds=seeds)


def common_utts(scored, preds, conds):
    sets = []
    for noise, snr in conds:
        for s in _seeds(preds, noise, snr):
            sets.append({k[3] for k in scored if k[:3] == (noise, snr, s)})
    return sorted(set.intersection(*sets))


def run_analysis(preds, freq, B=config.BOOTSTRAP_B, seed=config.BOOTSTRAP_SEED):
    conds = _conditions(preds)
    scored = score_all(preds, "full")
    scored_min = score_all(preds, "minimal")
    utts = common_utts(scored, preds, conds)
    arr = {c: per_utt_arrays(scored, preds, *c, utts, freq) for c in conds}
    clean = arr[("clean", None)]

    metric_rows, cat_rows = [], []
    for (noise, snr) in conds:
        a = arr[(noise, snr)]
        wer, lo, hi = bootstrap_rate_ci(a["err"], a["n"], B, seed)
        row = dict(noise=noise, snr=snr, n_utts=len(utts), ref_words=int(a["n"].sum()),
                   wer=wer, wer_ci_lo=lo, wer_ci_hi=hi,
                   sub_rate=a["S"].sum() / a["n"].sum(), del_rate=a["D"].sum() / a["n"].sum(),
                   ins_rate=a["I"].sum() / a["n"].sum())
        if noise == "clean":
            row.update(diff=0.0, diff_ci_lo=0.0, diff_ci_hi=0.0, excludes_zero=False)
        else:
            d, dlo, dhi = paired_bootstrap_diff(a["err"], clean["err"], clean["n"], B, seed)
            row.update(diff=d, diff_ci_lo=dlo, diff_ci_hi=dhi, excludes_zero=bool(dlo > 0 or dhi < 0))
        # spread over noise seeds (corpus WER per seed)
        per_seed = []
        for s in a["seeds"]:
            e = sum(sum(o[0] != "C" for o in scored[(noise, snr, s, u)][0]) for u in utts)
            nn = sum(scored[(noise, snr, s, u)][1] for u in utts)
            per_seed.append(e / nn)
        row.update(seed_wer_min=min(per_seed), seed_wer_max=max(per_seed), n_seeds=len(per_seed))
        # diagnostic: minimal normalization (lowercase + whitespace split)
        e = sum(sum(o[0] != "C" for o in scored_min[(noise, snr, s, u)][0])
                for s in a["seeds"] for u in utts) / len(a["seeds"])
        nn = sum(scored_min[(noise, snr, a["seeds"][0], u)][1] for u in utts)
        row.update(wer_minimal_norm=e / nn)
        metric_rows.append(row)

        for c in CATEGORIES:
            rate, rlo, rhi = bootstrap_rate_ci(a["cat_err"][c], a["cat_n"][c], B, seed)
            crow = dict(noise=noise, snr=snr, category=c, ref_words=int(a["cat_n"][c].sum()),
                        error_rate=rate, ci_lo=rlo, ci_hi=rhi)
            if noise == "clean":
                crow.update(diff=0.0, diff_ci_lo=0.0, diff_ci_hi=0.0, excludes_zero=False)
            else:
                d, dlo, dhi = paired_bootstrap_diff(a["cat_err"][c], clean["cat_err"][c],
                                                    clean["cat_n"][c], B, seed)
                crow.update(diff=d, diff_ci_lo=dlo, diff_ci_hi=dhi, excludes_zero=bool(dlo > 0))
            cat_rows.append(crow)

    return (pd.DataFrame(metric_rows), pd.DataFrame(cat_rows), scored, utts, arr)


def success_summary(metrics, cats):
    """Evaluate the pre-registered success criterion for each noise type."""
    out = {}
    clean_wer = float(metrics.loc[metrics.noise == "clean", "wer"].iloc[0])
    for noise in sorted(set(metrics.noise) - {"clean"}):
        m = metrics[metrics.noise == noise].sort_values("snr", ascending=False)
        noisiest = m.iloc[-1]
        sig = m[m.excludes_zero & (m["diff"] > 0)]
        first_snr = None if sig.empty else int(sig.snr.max())
        first_by_cat = {}
        for c in CATEGORIES:
            cc = cats[(cats.noise == noise) & (cats.category == c) & cats.excludes_zero & (cats["diff"] > 0)]
            first_by_cat[c] = None if cc.empty else int(cc.snr.max())
        detected = [v for v in first_by_cat.values() if v is not None]
        earlier = sorted([c for c, v in first_by_cat.items() if v is not None and v == max(detected)]) \
            if detected and len(set(detected)) > 1 else []
        out[noise] = dict(
            clean_wer=clean_wer, wer_at_noisiest=float(noisiest.wer), noisiest_snr=int(noisiest.snr),
            wer_ratio_noisiest_vs_clean=float(noisiest.wer / clean_wer) if clean_wer else None,
            ci_excludes_zero_at_noisiest=bool(noisiest.excludes_zero and noisiest["diff"] > 0),
            first_snr_with_significant_increase=first_snr,
            first_snr_by_category=first_by_cat,
            categories_degrading_earliest=earlier,
            criterion_met=bool(noisiest.excludes_zero and noisiest["diff"] > 0 and len(earlier) > 0),
        )
    return out


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def error_causes(scored, keys):
    """Heuristic grouping of every error in `keys` by cause (documented in the report)."""
    from .categories import NUMBER_WORDS
    cnt = defaultdict(int)
    for k in keys:
        for tag, r, h in scored[k][0]:
            if tag == "C":
                continue
            if tag == "D": cnt["dropped_word"] += 1
            elif tag == "I": cnt["inserted_word"] += 1
            elif r in NUMBER_WORDS or h in NUMBER_WORDS: cnt["number"] += 1
            elif _lev(r, h) <= 2: cnt["similar_spelling_or_sound"] += 1
            elif len(r) <= 3: cnt["short_word"] += 1
            else: cnt["other_substitution"] += 1
    return dict(cnt)


def _op_string(ops):
    out = []
    for tag, r, h in ops:
        out.append(r if tag == "C" else f"[{r}->{h}]" if tag == "S" else f"[-{r}]" if tag == "D" else f"[+{h}]")
    return " ".join(out)


def write_examples(scored, utts, path, noise="white", snr=0, k_good=3, k_bad=5):
    """Markdown of successes and failures for manual failure analysis."""
    rows = []
    for u in utts:
        ops, n = scored[(noise, snr, 0, u)]
        e = sum(o[0] != "C" for o in ops)
        rows.append((e / n, u, ops, n))
    good = [r for r in sorted(rows) if r[3] >= 10][:k_good]
    bad = sorted(rows, reverse=True)[:k_bad]
    with open(path, "w") as f:
        f.write(f"# Examples at {noise}, SNR {snr} dB (noise seed 0)\n\n"
                "Legend: [ref->hyp] substitution, [-ref] deletion, [+hyp] insertion.\n")
        for title, grp in (("Successes", good), ("Failures", bad)):
            f.write(f"\n## {title}\n")
            for w, u, ops, n in grp:
                f.write(f"\n**{u}** (utterance WER {w:.2f}, {n} words)\n\n{_op_string(ops)}\n")
