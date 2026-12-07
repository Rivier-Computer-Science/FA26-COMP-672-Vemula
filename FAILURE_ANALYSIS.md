# Failure analysis

Cases from the test-clean predictions of Whisper tiny (`results/predictions_test_whisper-tiny.jsonl`). Noisy cases use white noise and noise seed 0.

**Utterance IDs.** Each audio clip in LibriSpeech has an ID of the form `speaker-chapter-clip`. For example, `1089-134686-0018` is the 18th clip from chapter 134686 read by speaker 1089. Search for an ID in the predictions file to see every transcript of that clip under each noise condition.

**Notation.** Words are shown after normalization: `[ref->hyp]` substitution, `[-ref]` deletion, `[+hyp]` insertion. S, D and I are the counts of substitutions, deletions and insertions.

The cases were chosen by me to illustrate different causes, not sampled at random, so they show kinds of failures and not how common each kind is. The explanations of causes are hypotheses based on reading the transcripts. I did not inspect spectrograms or test the causes experimentally.

| Case | Utterance | Condition | What it shows |
|---|---|---|---|
| Rare word fails first | `1089-134686-0018` | clean, 10 dB, 0 dB | A rare word fails first, then errors spread at 0 dB |
| Clip that survives heavy noise | `1221-135767-0024` | 10 dB, 0 dB | Clips differ a lot in how well they survive 0 dB |
| Archaic words and names | `61-70970-0004` | clean | Errors on clean audio from rare and old-fashioned words |
| Spelling differences | `6829-68769-0015` | clean | Errors that come from spelling conventions, not hearing |
| Short words and merged words | `4507-16021-0032` | clean | Confusion between short function words and word boundaries |
| Repetition loops | `61-70970-0034`, `1995-1836-0013`, `4077-13751-0021` | 0 dB | The model repeats one word hundreds of times |

## Rare word fails first, then errors spread (`1089-134686-0018`, 41 reference words)
On clean audio the transcript is perfect. At 10 dB there is one error: `an [arid->erud] pleasure`. At 0 dB there are 15 substitutions and 3 insertions (18 errors, about 44% of the words), for example `arid`->`error`, `pleasure`->`splitter`, `obscure`->`silent`, `silences`->`church`, `hear`->`fear` and `feel`->`fear`, plus inserted words such as `a pure`. Many content words are replaced by different words, and several function words change too (`in`->`and`, `of`->`with`).
Likely cause (hypothesis): at 10 dB the model still recovers most words from context, and the rarer word `arid` fails first because it has the least contextual support. At 0 dB the noise is as loud as the speech, so the acoustic evidence for many words is weak.

## Clip that survives heavy noise (`1221-135767-0024`, 17 reference words)
On clean audio the transcript is perfect. At 10 dB there is one error (`cry`->`pry`). At 0 dB there are only two errors in 17 words (about 12%): `would not be [+passed] [pacified->upon]`, so the ending `pacified` became `passed upon`. The rest of the sentence is correct.
Likely cause (hypothesis): `passed upon` sounds similar to `pacified`, so this looks like a sound-alike error at the end. More importantly, this clip has far fewer errors at 0 dB than the rare-word clip above (12% vs. about 44%). The average 0 dB WER (65%) hides large differences between clips, which fits the 57% to 70% spread between noise draws.

## Archaic words and names (`61-70970-0004`, 34 reference words, clean audio)
Six substitutions and two insertions (about 24% of the words), even without added noise: `whilst`->`will`, `wear montfichet's`->`monkfish shaze` (with an inserted `where`), `scutcheon`->`and` (with an inserted `stutch`), and `ne'er`->`never`.
Likely cause (hypothesis): `montfichet's` and `scutcheon` are rare, and `whilst` and `ne'er` are archaic, so the model likely has little experience with these words and spellings. `monkfish` is possibly a sound-alike for `wear montfichet's`. Whisper tiny is also the smallest model, so it may be less robust to rare words.

## Spelling differences, not recognition errors (`6829-68769-0015`, 21 reference words, clean audio)
Five substitutions and three insertions (about 38%): `an`->`and`, `dunno`->`don't know`, `worst`->`worse`, `dyin`->`die in`, `another`->`the other`.
Likely cause: the reference follows a colloquial spelling (`an`, `dunno`, `dyin`), and Whisper wrote standard English with similar meaning. These count as errors in WER because my normalization does not map such spellings, so a part of the 6.9% clean WER is non-acoustic. This is a limit of using exact word matching.

## Short function words and merged words (`4507-16021-0032`, clean audio)
Six substitutions, one deletion and one insertion. Examples: `those who [weep->reap] [and->in] those who curse`, and `those who [-fast] [and->fasten] those who devour`, where two words (`fast and`) became one (`fasten`). Also `[to->two]` and `[where->are]`.
Likely cause (hypothesis): short words like `and` and `in` are brief, unstressed and acoustically close, which fits the pattern from the dev set, where `and`->`in` was the most frequent substitution on clean audio (5 times). `fast and`->`fasten` is a boundary error, where two words were heard as one.

## Repetition loops at 0 dB (`61-70970-0034`, `1995-1836-0013`, `4077-13751-0021`)
In some 0 dB clips the output repeats one word hundreds of times:
- A 9-word reference (`NAY NAY LORDING ANSWERED WARRENTON WITH A HALF LAUGH`) produced 222 words beginning `Day, day, day, day...`.
- A 14-word reference (`MARY TAYLOR HOWEVER RELATED THE TALE OF ZORA...`) produced 222 words of `Mary, Mary, Mary...`.
- A 52-word reference produced 443 words: a poor start (`It is easy to recognize a lot of 80 by 80% of the total`) followed by `total total total...`.
Effect: each loop adds over 200 insertions against a reference of 9 to 52 words. This explains why the insertion rate rises from 1.1% (clean) to 18.9% (white noise, 0 dB), and why 0 dB WER depends strongly on the noise draw.
Likely cause (hypothesis): with greedy decoding and no repetition safeguard, a decoder can get stuck repeating a token when the audio gives it weak evidence. The outputs of 222 and 443 words are consistent with the decoder running until its length limit, but I did not verify this. I did not test a decoding change (for example a repetition penalty), so I cannot say how much it would help.

## What this analysis does not show
- It does not show how frequent each failure type is across the test set. Frequencies are in `results/test_whisper-tiny_error_causes.csv`, whose labels are heuristic.
- It does not prove the causes. Each explanation is a plausible reading of the transcripts. Confirming them would need listening tests, spectrogram analysis or controlled experiments.
- The clean-audio errors (archaic words, spelling differences, and short or merged words) are not caused by noise. They show that part of the baseline error comes from rare words, spelling conventions and short function words.
