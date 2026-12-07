# FA26-COMP-672-Vemula

---

# How does background noise affect speech-recognition errors?

Controlled evaluation of a pretrained recognizer (**Whisper tiny**, used unchanged) on **LibriSpeech** read speech with synthetic noise added at fixed signal-to-noise ratios (SNR). Course project, Speech and Language Processing (COMP 672).
Author: Vindhya Vemula.

**Question.** How much does word error rate (WER) increase as synthetic background noise gets louder, and which kinds of words are the first to be recognized incorrectly? The only factor varied is SNR (clean, 20, 10, 5, 0 dB) for two noise types (white noise and a low-frequency, fan-like hum). The model, utterances, normalization and scoring are fixed.

> Synthetic noise added to clean recordings is a *controlled proxy*, not real-world performance (no room echo, microphone differences or competing talkers). LibriSpeech covers a narrow range of speakers and speaking styles.

## Contents
- [What is my own code vs. unchanged](#what-is-my-own-code-vs-unchanged)
- [Project structure](#project-structure)
- [Reproduce](#reproduce)
- [Design decisions](#design-decisions-fixed-before-test-results-were-seen)
- [Results](#results)
- [Notes and limitations](#notes-and-limitations)
- [Outputs](#outputs)
- [Acknowledgments and AI assistance](#acknowledgments-and-ai-assistance)

## What is my own code vs. unchanged
| Own implementation | Used unchanged |
|---|---|
| noise generation and SNR mixing (`src/noise.py`), text normalization (`src/normalize.py`), alignment and WER (`src/score.py`), bootstrap (`src/stats.py`), word categories and analysis (`src/categories.py`, `src/analysis.py`), plots, scripts, tests | Whisper model and processor (Hugging Face `transformers`), LibriSpeech audio |

## Project structure
```
.
├── README.md                  this file
├── FAILURE_ANALYSIS.md        six annotated success and failure examples grouped by cause
├── LICENSE                    AGPL-3.0, from the course repository
├── requirements.txt           Python dependencies
├── requirements-lock.txt      exact versions used for the experiments
├── ENVIRONMENT.md             software, hardware, model commit hashes, seeds and settings
├── src/                       library code
│   ├── config.py              all experiment settings: seeds, SNR levels, noise types, models, bootstrap size
│   ├── data.py                LibriSpeech download, split IDs, speaker-overlap check, dev word frequencies
│   ├── noise.py               white / hum / babble noise generation and SNR mixing
│   ├── transcribe.py          Whisper wrapper (greedy decoding, English, transcribe)
│   ├── normalize.py           text normalization applied to reference and hypothesis
│   ├── score.py               word alignment and WER (substitutions, deletions, insertions)
│   ├── stats.py               bootstrap confidence intervals and paired differences
│   ├── categories.py          word categories (function, number, long/rare, other content)
│   ├── analysis.py            scoring of saved predictions, tables, success criterion, failure examples
│   ├── plots.py               figures
│   └── audio_guard.py         input checks for empty, silent, corrupted or too-long audio
├── scripts/                   command-line entry points, in execution order
│   ├── make_splits.py         1. download data, fix utterance IDs
│   ├── run_experiment.py      2. add noise, transcribe, save predictions (resumable)
│   ├── analyze.py             3. metrics, bootstrap, categories, figures
│   ├── infer.py               single-clip inference with input guards
│   └── demo.py                optional Gradio demo (not part of the evidence)
├── tests/                     unit tests and the jiwer cross-check
├── splits/                    fixed utterance IDs (dev, test) and dev word frequencies
├── results/                   predictions, metrics, category tables, figures, run_info.json
└── data/                      downloaded LibriSpeech audio (not committed; recreate with make_splits.py)
```

## Reproduce
Works in Google Colab or on any machine. CPU is enough; a GPU is faster (about 0.1 s per transcription on a Colab T4).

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

Exact library versions are in `requirements-lock.txt`; hardware, runtime, resolved model commit hashes, seeds and settings are in `ENVIRONMENT.md` (generated from `results/run_info.json` and `src/config.py`).

`run_experiment.py` is resumable: finished transcriptions are cached in `results/predictions_*.jsonl`. The resolved model commit, library versions, hardware and runtime are saved in `results/run_info.json`. In Colab, put `!` before each command.

## Design decisions (fixed before test results were seen)
- **Data:** official OpenSLR dev-clean (development) and test-clean (final evaluation). Utterances longer than 30 s are excluded (Whisper's window). 100 dev and 250 test utterance IDs were sampled with seed 42 and saved in `splits/`. Speaker disjointness between dev and test is asserted in `scripts/make_splits.py` (40 speakers each, no overlap).
- **Noise:** white noise, and a hum (60/120/180 Hz harmonics plus noise low-passed at 400 Hz). SNR is computed per utterance over the whole clip; noise is looped or cropped to the clip length; the mix is not clipped, so SNR is exact (asserted within 0.1 dB at run time). The noise seed is the CRC32 of `utt_id|noise|seed`, with 3 seeds per noisy condition. A `babble` noise type is implemented but was not used.
- **Decoding:** greedy, English, transcribe. No beam search, no temperature fallback, no repetition safeguards.
- **Normalization (applied to both reference and hypothesis):** lowercase, digits to words (years 1100-1999 read as pairs), `%` and `&`, hyphens split, punctuation removed (apostrophes kept), Mr/Mrs/Dr/St expanded. Diagnostic: WER with minimal normalization (lowercase and whitespace split only) is reported next to it.
- **WER:** corpus WER = total (substitutions + deletions + insertions) / total reference words. An empty hypothesis scores all deletions.
- **Uncertainty:** paired, utterance-level bootstrap (B = 10,000) against clean audio on the same utterances. Per-utterance error counts are averaged over the 3 noise seeds first; the per-seed corpus-WER minimum and maximum are reported separately.
- **Word categories** (priority order): `number` (fixed set of number words), `function` (fixed stop-word list), `long_rare` (at least 8 letters, or dev-clean frequency of 2 or less), `other_content`. Substitutions and deletions are attributed to the reference word's category; insertions are reported as a separate total. "Fails first" is defined as the highest SNR at which a category's paired-bootstrap difference from clean excludes zero.
- **Success criterion:** the 95% CI of (WER at 0 dB minus clean WER) excludes zero, and at least one category is first detected at a higher SNR than others. Otherwise the result is reported as a negative finding.

## Results
Whisper tiny, 250 test-clean utterances, 3 noise draws per noisy condition. WER with 95% bootstrap confidence interval.

| SNR | White noise | Hum |
|---|---|---|
| Clean | 6.9% (5.9-8.0) | 6.9% (5.9-8.0) |
| 20 dB | 8.6% (7.4-10.0) | 6.8% (5.8-7.9) |
| 10 dB | 15.4% (13.7-17.1) | 7.2% (6.1-8.2) |
| 5 dB | 28.9% (25.3-33.5) | 7.2% (6.2-8.3) |
| 0 dB | 65.1% (54.2-78.1) | 7.8% (6.7-8.8) |

- **White noise** raises WER at every level; each level differs from clean in the paired bootstrap. At 0 dB WER is about 9.4 times the clean rate.
- **Hum** differs from clean only at 0 dB (+0.8 points, CI 0.2 to 1.5). At 20, 10 and 5 dB it cannot be distinguished from clean audio. The success criterion's category condition is not met for hum.
- **Error types (white noise):** substitutions dominate until 5 dB. At 0 dB the insertion rate rises from 1.1% (clean) to 18.9%, about 29% of the 0 dB WER.
- **Repetition failure:** at 0 dB the decoder sometimes repeats one word hundreds of times. Example: a 9-word reference (`NAY NAY LORDING ANSWERED WARRENTON WITH A HALF LAUGH`) produced 222 words beginning "Day, day, day, day...". Because this depends on the noise draw, 0 dB white-noise WER ranges from 57% to 70% across the three draws.
- **Formatting:** with lowercase-only scoring, clean WER is 18.2%; with my normalization it is 6.9%, so about 11 points of raw WER come from formatting differences, not recognition errors.

### Which words fail first (white noise, error rate on substitutions and deletions)

| Category | Reference words | Clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|---|
| function | 2,573 | 3.3% | 4.6% | 9.0% | 17.3% | 37.8% |
| other content | 1,220 | 4.3% | 5.4% | 11.0% | 21.2% | 45.9% |
| long / rare | 1,037 | 14.2% | 17.3% | 27.5% | 43.3% | 68.1% |
| number | 56 | 0.0% | 1.8% | 4.2% | 9.5% | 26.2% |

The answer depends on how "first" is defined. Long and rare words have the highest error rate at every level (about four times the function-word rate even on clean audio). Function words grow fastest relative to their clean rate (about 11 times at 0 dB, against about 4.8 times for long and rare words). In the "first detected" analysis, function, long/rare and other content are tied at 20 dB. Number words are detected later (10 dB), but there are only 56 number-word tokens, so their intervals are wide and no conclusion is drawn about them.

### Secondary comparison: Whisper base vs. tiny
Both models on the same first 100 test utterances, white noise:

| Model | Clean | 20 dB | 10 dB | 5 dB | 0 dB |
|---|---|---|---|---|---|
| tiny | 5.8% | 6.7% | 13.1% | 25.7% | 67.3% |
| base | 3.8% | 4.3% | 8.1% | 19.4% | 36.5% |

Base has lower WER at every level. The two models were compared with separate confidence intervals, not a paired test between models, so the result is described as lower WER, not significantly lower.

Full tables: `results/test_whisper-tiny_metrics.csv`, `results/test_whisper-tiny_categories.csv`, `results/test_whisper-base_metrics.csv`, `results/test_whisper-tiny_first100_metrics.csv`. Figures are in `results/figures/`. Examples for failure analysis are in `results/*_examples_*.md`.

## Notes and limitations
- **Synthetic noise on read speech.** Results describe the conditions tested (added white noise and hum on clean audiobook recordings). They do not describe real environments, conversational speech, other accents, children or other languages.
- **Normalization was not tuned.** I inspected the most frequent clean-audio mismatches on dev-clean (substitutions, deletions and insertions) and found no formatting problems that justified a rule change, so the rules in `src/normalize.py` are unchanged since the first commit. The same applies to `src/categories.py` and `src/config.py`.
- **Dev and test runs.** The development run was done first and the test run once afterward. Both were committed together with their analyses, so the commit history does not separate them.
- **Error-cause counts.** An early version of `error_causes.csv` summed counts across the 3 noise seeds; this was corrected to per-seed averages (commit "Fix error-cause counts to per-seed averages"). The cause labels are heuristics (for example, "spelling-similar" uses character edit distance only).
- **Decoding.** Greedy decoding without repetition safeguards produces the repetition loops at 0 dB, which inflate insertions. A decoding change was not tested.
- **Hum and the category criterion.** The hum effect is small and the category criterion is not met for hum.
- **Sample size.** 250 utterances for tiny and 100 for base; number-word results rest on 56 tokens.

## Outputs
`results/*_metrics.csv` (WER, CI, substitution/deletion/insertion rates, seed spread, minimal-normalization WER), `*_categories.csv`, `*_error_causes.csv`, `*_success_criterion.json`, `*_examples_*.md` (successes and failures for manual failure analysis), `FAILURE_ANALYSIS.md` (written failure analysis with utterance IDs), `figures/*.png`, `predictions_*.jsonl` (every transcript, with utterance ID, noise type, SNR and seed), `run_info.json`.

## Acknowledgments 
I chose the research question, the noise types and SNR levels, and the success criterion in my proposal. I set up the Colab environment and the GitHub repositories, ran the unit tests, ran the dev and test experiments and the Whisper base comparison, and checked my scorer against `jiwer` (identical WER on the dev run). I inspected the most frequent clean-audio mismatches on dev-clean and decided not to change the normalization rules. I also re-ran the analysis after noticing the error-cause counts were summed across noise seeds, and re-ran the tiny vs. base comparison on the same 100 utterances. I read the failure transcripts from the test run and can explain how noise mixing, normalization, scoring and the bootstrap work, and why the 0 dB results vary between noise draws.

I used Claude (Anthropic) as a development assistant to help troubleshoot coding issues, debug implementation problems, discuss experimental design decisions, understand model behavior, and review technical approaches during the project. All experimental runs, data analysis, result verification, interpretation of findings.

Reused libraries: PyTorch, Hugging Face Transformers, NumPy, SciPy, pandas, matplotlib, soundfile, jiwer (test cross-check only).
Data: LibriSpeech (Panayotov et al., 2015), from openslr.org/12, licensed under CC BY 4.0.
Model: Whisper (Radford et al., 2023), `openai/whisper-tiny` and `openai/whisper-base`.
