"""Pretrained Whisper, used UNCHANGED with fixed decoding (greedy, English, transcribe)."""
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from . import config


class Transcriber:
    def __init__(self, model_id, revision=None, device=None):
        self.model_id = model_id
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = WhisperProcessor.from_pretrained(model_id, revision=revision)
        self.model = WhisperForConditionalGeneration.from_pretrained(model_id, revision=revision)
        self.model.eval().to(self.device)
        self.commit = getattr(self.model.config, "_commit_hash", None)

    @torch.no_grad()
    def __call__(self, audios):
        feats = self.processor(list(audios), sampling_rate=config.SAMPLE_RATE,
                               return_tensors="pt").input_features.to(self.device)
        out = self.model.generate(feats, language="en", task="transcribe",
                                  num_beams=1, do_sample=False)
        return [t.strip() for t in self.processor.batch_decode(out, skip_special_tokens=True)]
