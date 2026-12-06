# FA26-COMP-672-Vemula

---

# How does background noise affect speech-recognition errors?

Controlled evaluation of a pretrained recognizer (**Whisper tiny**, used unchanged) on **LibriSpeech** read 
speech with synthetic noise added at fixed signal-to-noise ratios (SNR). Course project, 
Speech and Language Processing (COMP 672). Author: Vindhya Vemula.

**Question.** How much does word error rate (WER) increase as synthetic background noise gets louder, and 
which kinds of words are the first to be recognized incorrectly? The only factor varied is SNR (clean, 20, 10, 5, 0 dB) 
for two noise types (white noise and a low-frequency, fan-like hum). The model, utterances, normalization and scoring are fixed.

> Synthetic noise added to clean recordings is a controlled proxy, not real-world performance (no room echo, microphone differences or competing talkers). LibriSpeech covers a narrow range of speakers and speaking styles.

**Contents**
-> What is my own code vs. unchanged
-> Reproduce
-> Design decisions
-> Results
-> Notes and limitations
-> Outputs
-> Acknowledgments and AI assistance

## What is my own code vs. unchanged
**Own implementation**	                                                              **Used unchanged**
noise generation and SNR mixing (src/noise.py),                 Whisper model and processor (Hugging Face transformers), LibriSpeech audio                         
alignment and WER (src/score.py), 
bootstrap (src/stats.py), 
word categories and analysis (src/categories.py, 
src/analysis.py), plots, scripts, tests


## Reproduce (Google Colab or any machine; CPU is enough, GPU is faster)
```bash
git clone <this repo> && cd <repo>
pip install -r requirements.txt
python -m unittest discover -s tests             # offline checks: SNR accuracy, scorer, bootstrap, input guards

python scripts/make_splits.py                     # downloads dev/test-clean (~0.6 GB), checks no speaker overlap, fixes utterance IDs
python scripts/run_experiment.py --split dev --n 20      # timing run
python scripts/run_experiment.py --split dev             # development run
python tests/validate_with_jiwer.py results/predictions_dev_whisper-tiny.jsonl
python scripts/analyze.py --preds results/predictions_dev_whisper-tiny.jsonl --tag dev_whisper-tiny

# normalization and categories frozen (src/normalize.py, src/categories.py), then:
python scripts/run_experiment.py --split test
python scripts/analyze.py --preds results/predictions_test_whisper-tiny.jsonl --tag test_whisper-tiny

# secondary comparison (larger model, first 100 test utterances)
python scripts/run_experiment.py --split test --model openai/whisper-base --n 100
python scripts/analyze.py --preds results/predictions_test_whisper-base.jsonl --tag test_whisper-base

python scripts/infer.py some_clip.wav --noise white --snr 5      # single clip, with input guards
python scripts/demo.py                                           # optional Gradio demo (not part of the evidence)
```
`run_experiment.py` is resumable: finished transcriptions are cached in `results/predictions_*.jsonl`.
Resolved model commit, library versions, hardware and runtime go to `results/run_info.json`.
In Colab, use `!` before each command and enable a GPU runtime if you want it faster.

## Design decisions (fixed before test results were seen)
- **Data:** official OpenSLR dev-clean (development) and test-clean (final); utterances > 30 s excluded
  (Whisper window); 100 dev / 250 test IDs sampled with seed 42 and saved in `splits/`. Speaker disjointness is asserted.
- **Noise:** white, and a hum (60/120/180 Hz harmonics + 400 Hz low-passed noise). SNR is per utterance over the full clip;
  noise is looped/cropped to clip length; no clipping, so SNR is exact (asserted within 0.1 dB at run time).
  Noise seed = CRC32 of `utt_id|noise|seed`, 3 seeds per noisy condition. Optional `babble` noise is implemented (add to `NOISE_TYPES`).
- **Decoding:** greedy, English, transcribe; no beam search, no temperature fallback.
- **Normalization (both sides):** lowercase, digits to words (years 1100-1999 read as pairs), `%`/`&`, hyphens split, punctuation removed
  (apostrophes kept), Mr/Mrs/Dr/St expanded. Diagnostic: WER with *minimal* normalization (lowercase + whitespace split) is reported next to it.
- **WER:** corpus WER = total (S+D+I) / total reference words. An empty hypothesis scores all-deletions.
- **Uncertainty:** paired utterance-level bootstrap (B = 10,000) vs. clean on the same utterances; per-utterance error counts are
  averaged over the 3 noise seeds first; the per-seed corpus-WER min/max is reported separately.
- **Word categories** (priority order): `number` (fixed number-word set), `function` (fixed stop-word list),
  `long_rare` (>= 8 letters or dev-clean frequency <= 2), `other_content`. Substitutions and deletions are attributed to the reference
  word's category; insertions are reported as a separate total. "Fails first" = the highest SNR at which a category's paired-bootstrap
  difference from clean excludes zero (`*_success_criterion.json`).
- **Success criterion:** 95% CI of (WER at 0 dB - clean WER) excludes zero, **and** at least one category is first detected at a higher SNR than others.
  Otherwise the result is reported as a negative finding and investigated.

## Outputs
`results/*_metrics.csv` (WER, CI, S/D/I rates, seed spread, minimal-normalization WER), `*_categories.csv`, `*_error_causes.csv`,
`*_success_criterion.json`, `*_examples_*.md` (successes/failures for manual failure analysis), `figures/*.png`.

## Results
_To be filled in after running the experiment._

## Acknowledgments and AI assistance
Code in this repository was drafted with Claude (Anthropic) and then run, checked and edited by the author. Replace this paragraph with your
own account of what you wrote, changed and verified. Reused libraries: PyTorch, Hugging Face Transformers, NumPy, SciPy, pandas, matplotlib, soundfile, jiwer (test cross-check only).
Data: LibriSpeech (Panayotov et al., 2015), CC BY 4.0, from openslr.org/12 (confirm the license on that page and record it here).
Model: Whisper (Radford et al., 2023), `openai/whisper-tiny`.
