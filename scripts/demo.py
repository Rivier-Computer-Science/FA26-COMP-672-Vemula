"""Optional Gradio demo for the video (NOT part of the evidence). Mic audio is processed in memory and never stored."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gradio as gr
import numpy as np
from src import config
from src.audio_guard import AudioError, prepare
from src.noise import make_noise, mix_at_snr
from src.transcribe import Transcriber

tr = Transcriber(config.PRIMARY_MODEL)

def run(audio, noise, snr):
    if audio is None:
        return "Please upload or record a clip."
    sr, x = audio
    x = x.astype(np.float32) / (np.iinfo(x.dtype).max if np.issubdtype(x.dtype, np.integer) else 1.0)
    try:
        x = prepare(x[:, None] if x.ndim == 1 else x, sr)
    except AudioError as e:
        return f"Cannot transcribe: {e}"
    if noise != "none":
        x, _ = mix_at_snr(x, make_noise(noise, len(x), np.random.default_rng(0)), snr)
    return tr([x])[0] or "(empty transcript)"

gr.Interface(run, [gr.Audio(), gr.Radio(["none", "white", "hum"], value="none"), gr.Slider(0, 20, value=10, label="SNR (dB)")],
             "text", title="Whisper tiny under added noise").launch()
