"""Input validation for the single-clip inference script and the demo."""
import numpy as np
from math import gcd
from scipy.signal import resample_poly

from . import config


class AudioError(Exception):
    """Raised for empty, silent, corrupted or unsupported audio."""


def read_any(path):
    try:
        import soundfile as sf
        x, sr = sf.read(path, dtype="float32", always_2d=True)
    except ImportError:                       # fallback: WAV only
        from scipy.io import wavfile
        try:
            sr, x = wavfile.read(path)
        except Exception as e:
            raise AudioError(f"unsupported or corrupted file: {e}")
        x = x.astype(np.float32) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1.0)
        x = x[:, None] if x.ndim == 1 else x
    except FileNotFoundError:
        raise AudioError(f"file not found: {path}")
    except Exception as e:
        raise AudioError(f"unsupported or corrupted file: {e}")
    return x, sr


def prepare(x, sr, max_s=config.MAX_DURATION_S, silence_rms=1e-4):
    """Validate an (n, channels) float array and return 16 kHz mono float32."""
    if x is None or x.size == 0:
        raise AudioError("empty audio")
    if not np.all(np.isfinite(x)):
        raise AudioError("audio contains NaN/inf (corrupted)")
    x = x.mean(axis=1) if x.ndim == 2 else x
    if sr != config.SAMPLE_RATE:
        g = gcd(int(sr), config.SAMPLE_RATE)
        x = resample_poly(x, config.SAMPLE_RATE // g, int(sr) // g)
    dur = len(x) / config.SAMPLE_RATE
    if dur < 0.1:
        raise AudioError(f"clip too short ({dur:.2f} s)")
    if dur > max_s:
        raise AudioError(f"clip too long ({dur:.1f} s > {max_s:.0f} s limit)")
    if np.sqrt(np.mean(x ** 2)) < silence_rms:
        raise AudioError("audio is silent")
    return x.astype(np.float32)


def load_clip(path):
    x, sr = read_any(path)
    return prepare(x, sr)
