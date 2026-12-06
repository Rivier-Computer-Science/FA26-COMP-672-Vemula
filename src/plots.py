import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .categories import CATEGORIES


def _xs(metrics):
    snrs = sorted(metrics.snr.dropna().unique(), reverse=True)
    pos = {None: 0}
    pos.update({s: i + 1 for i, s in enumerate(snrs)})
    labels = ["clean"] + [f"{int(s)} dB" for s in snrs]
    return pos, labels


def plot_wer(metrics, path):
    pos, labels = _xs(metrics)
    fig, ax = plt.subplots(figsize=(6, 4))
    clean = metrics[metrics.noise == "clean"].iloc[0]
    for noise in sorted(set(metrics.noise) - {"clean"}):
        m = metrics[metrics.noise == noise].sort_values("snr", ascending=False)
        x = [0] + [pos[s] for s in m.snr]
        y = [clean.wer] + list(m.wer)
        lo = [clean.wer_ci_lo] + list(m.wer_ci_lo)
        hi = [clean.wer_ci_hi] + list(m.wer_ci_hi)
        ax.errorbar(x, y, yerr=[np.array(y) - lo, np.array(hi) - y], marker="o", capsize=3, label=noise)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
    ax.set_xlabel("SNR"); ax.set_ylabel("WER"); ax.set_title("WER vs. SNR (95% bootstrap CI)")
    ax.legend(); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_categories(cats, path):
    noises = sorted(set(cats.noise) - {"clean"})
    pos, labels = _xs(cats)
    fig, axes = plt.subplots(1, len(noises), figsize=(5.5 * len(noises), 4), sharey=True, squeeze=False)
    for ax, noise in zip(axes[0], noises):
        for c in CATEGORIES:
            clean = cats[(cats.noise == "clean") & (cats.category == c)].iloc[0]
            m = cats[(cats.noise == noise) & (cats.category == c)].sort_values("snr", ascending=False)
            ax.plot([0] + [pos[s] for s in m.snr], [clean.error_rate] + list(m.error_rate), marker="o", label=c)
        ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels)
        ax.set_title(f"{noise} noise"); ax.set_xlabel("SNR")
    axes[0][0].set_ylabel("error rate (S + D) per reference word"); axes[0][-1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def plot_sdi(metrics, path):
    m = metrics.copy()
    m["label"] = [("clean" if r.noise == "clean" else f"{r.noise}\n{int(r.snr)} dB") for r in m.itertuples()]
    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(m)), 4))
    bottom = np.zeros(len(m))
    for col, name in (("sub_rate", "substitutions"), ("del_rate", "deletions"), ("ins_rate", "insertions")):
        ax.bar(m.label, m[col], bottom=bottom, label=name); bottom += m[col].values
    ax.set_ylabel("rate per reference word"); ax.set_title("Error types"); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)
