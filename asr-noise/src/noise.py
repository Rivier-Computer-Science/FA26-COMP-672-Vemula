"""Synthetic noise generation and SNR mixing (own implementation)."""
import numpy as np
from scipy.signal import butter, sosfilt

from .config import SAMPLE_RATE


def _fit_length(x, n):
    """Loop (tile) or crop x to exactly n samples."""
    if len(x) < n:
        x = np.tile(x, int(np.ceil(n / len(x))))
    return x[:n]


def make_noise(kind, n, rng, sr=SAMPLE_RATE, babble_pool=None):
    """Return n samples of noise of the given kind, drawn from rng (reproducible)."""
    if kind == "white":
        return rng.standard_normal(n)
    if kind == "hum":
        t = np.arange(n) / sr
        tones = np.zeros(n)
        for f, a in [(60, 1.0), (120, 0.6), (180, 0.4)]:   # fan/mains-like harmonics
            tones += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        sos = butter(4, 400, btype="low", fs=sr, output="sos")
        rumble = sosfilt(sos, rng.standard_normal(n))
        rumble /= (np.std(rumble) + 1e-12)
        tones /= (np.std(tones) + 1e-12)
        return tones + 0.5 * rumble
    if kind == "babble":
        if not babble_pool:
            raise ValueError("babble noise needs babble_pool (list of other utterances)")
        k = min(5, len(babble_pool))
        picks = rng.choice(len(babble_pool), size=k, replace=False)
        out = np.zeros(n)
        for i in picks:
            clip = _fit_length(np.asarray(babble_pool[i], dtype=np.float64), n)
            out += np.roll(clip, int(rng.integers(0, n)))
        return out
    raise ValueError(f"unknown noise kind: {kind}")


def mix_at_snr(speech, noise, snr_db):
    """Scale noise so power(speech)/power(scaled noise) = snr_db, then add.

    SNR is computed per utterance over the whole clip. Noise is looped/cropped to
    the speech length. The mixture is kept in float and is NOT clipped, so the SNR
    is exact (the recognizer's feature extractor takes float audio directly).
    Returns (mixed, scaled_noise).
    """
    speech = np.asarray(speech, dtype=np.float64)
    noise = _fit_length(np.asarray(noise, dtype=np.float64), len(speech))
    p_s = np.mean(speech ** 2)
    p_n = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(p_s / (p_n * 10 ** (snr_db / 10)))
    scaled = scale * noise
    return (speech + scaled).astype(np.float32), scaled


def measured_snr_db(speech, scaled_noise):
    """SNR actually present in a mixture (used by the unit test and sanity checks)."""
    p_s = np.mean(np.asarray(speech, dtype=np.float64) ** 2)
    p_n = np.mean(np.asarray(scaled_noise, dtype=np.float64) ** 2)
    return 10 * np.log10(p_s / p_n)
