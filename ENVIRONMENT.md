# Environment, seeds and run information

## Software (see requirements-lock.txt)
Python 3.13.16, torch 2.14.1+cu130, transformers 5.24.0, numpy 2.4.6.
Machine: Linux-6.6.159+-x86_64-with-glibc2.39 (x86_64); GPU: Tesla T4.

## Pretrained models (used unchanged)
Identifiers and resolved Hugging Face commit hashes recorded at run time. Processor: WhisperProcessor from the same model repository.
Decoding: greedy (num_beams=1, no sampling), language="en", task="transcribe". No prompts.

| Run | Model | Commit | Device | Transcriptions | Seconds |
|---|---|---|---|---|---|
| dev/whisper-tiny | openai/whisper-tiny | `None` | Tesla T4 | 0 | 0 |
| test/whisper-tiny | openai/whisper-tiny | `None` | Tesla T4 | 0 | 0 |
| test/whisper-base | openai/whisper-base | `None` | Tesla T4 | 0 | 0 |

`Transcriptions` counts only those generated in that invocation (runs are resumable, so a run can be split across invocations).

## Seeds and settings (src/config.py)
- Utterance sampling seed: 42 (100 dev and 250 test utterances; IDs in splits/)
- Noise types: ['white', 'hum']; SNR levels (dB): [20, 10, 5, 0]; noise seeds: [0, 1, 2]
  (per-utterance noise seed = CRC32 of "utt_id|noise|seed")
- Bootstrap: B=10000, seed 0
- Batch size: 16
- Primary model: openai/whisper-tiny; secondary model: openai/whisper-base
