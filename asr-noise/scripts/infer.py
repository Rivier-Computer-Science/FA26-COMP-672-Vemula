"""Transcribe ONE clip. Handles empty, silent, corrupted, too-long and unsupported audio.

Usage: python scripts/infer.py clip.wav [--noise white|hum --snr 5] [--model openai/whisper-tiny]
Exit codes: 0 ok, 2 invalid audio.
"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from src import config
from src.audio_guard import AudioError, load_clip
from src.noise import make_noise, mix_at_snr

ap = argparse.ArgumentParser()
ap.add_argument("path")
ap.add_argument("--model", default=config.PRIMARY_MODEL)
ap.add_argument("--noise", choices=["white", "hum"])
ap.add_argument("--snr", type=float, default=10)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()

try:
    x = load_clip(a.path)
except AudioError as e:
    print(f"ERROR: {e}", file=sys.stderr); sys.exit(2)
if a.noise:
    x, _ = mix_at_snr(x, make_noise(a.noise, len(x), np.random.default_rng(a.seed)), a.snr)
from src.transcribe import Transcriber
print(Transcriber(a.model)([x])[0])
