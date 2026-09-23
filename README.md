# Score-e-oke

A Python karaoke-scoring prototype. The eventual goal is to score a performance out of 100 using two independently inspectable components:

1. **Melody accuracy** — how closely a singer's performed pitch follows a reference melody over time.
2. **Lyric accuracy** — whether the singer vocalizes the expected words rather than only the tune.

This repository intentionally starts as an exploration rather than a committed implementation. Library choices, scoring weights, data sources, and acceptance rules should be decided before code is added.

## Product questions to settle first

- What is the input: a live microphone, an uploaded vocal recording, or a full karaoke backing track plus vocals?
- Will the reference contain isolated vocals / MIDI / a pitch contour, or only the commercially mixed song?
- Is scoring intended per phrase, per line, or only for a whole performance?
- What feedback should a singer receive besides a final score?
- Which transformations should be tolerated: octave changes, key changes, timing drift, ornamentation, missed notes, or spoken lyrics?
- What recordings and lyrics may be stored, and what licensing/privacy rules apply?

These answers have a large effect on model and library selection. In particular, extracting a reliable melody from a fully mixed commercial recording is substantially harder than scoring against a prepared vocal or MIDI reference.

## Suggested prototype shape

Before building a real-time machine, test with short, licensed clips and known reference data:

1. Prepare a reference for a short lyric phrase: timestamps, expected words, and a melody representation (preferably MIDI/notes or a curated pitch contour).
2. Record one vocal performance for the same phrase.
3. Extract a time-stamped fundamental-frequency (F0/pitch) track for both reference and performance.
4. Align the tracks in time, ignore unvoiced/low-confidence frames, and calculate several candidate melody metrics.
5. Transcribe or force-align the performance against the expected lyric line and calculate word-level metrics.
6. Save intermediate artifacts (audio, pitch tracks, alignment, transcript, per-frame/per-word errors) so scoring can be inspected visually.
7. Collect examples people judge as good/bad, then tune or validate the score against those judgments.

Keep the melody and lyric scores separate during experimentation. Combining them into a 100-point score is a product decision that is best made after each component behaves credibly on its own.

## Melody accuracy

Your pitch-contour idea is a sound starting point, with a few important additions.

### Represent pitch musically

Use F0 in Hz for extraction, but compare voiced values in cents or semitones:

```text
semitones = 12 * log2(frequency_hz / reference_hz)
```

This makes an equal musical interval produce an equal numerical difference. Mark silence and unvoiced consonants separately rather than treating them as pitch errors.

### Align before comparing

A singer will rarely be exactly on the reference timeline. Compare corresponding notes/frames only after alignment. Start with a simple offset or beat/phrase-based alignment; experiment with dynamic time warping (DTW) if timing variation needs to be tolerated. DTW can hide timing mistakes if unconstrained, so its warping window and any timing penalty are scoring-policy choices.

### Candidate measurements to explore

Do not assume mean and standard deviation alone are enough. Evaluate several metrics on annotated performances:

- median or mean absolute pitch error in cents, on confident voiced frames;
- percentage of frames within a tolerance (for example, 50 or 100 cents);
- signed pitch bias (consistently sharp or flat);
- pitch-error spread / stability within sustained notes;
- note onset and duration/timing agreement;
- voiced coverage, to distinguish missing melody from inaccurate pitch;
- contour similarity, for cases where exact pitch is less important than melodic shape.

Use robust statistics (median, percentile, trimmed mean) because octave-tracking failures and brief bad frames can dominate a plain mean.

### Octave and key tolerance

For a future policy that accepts octave shifts, compare pitch classes or minimize error over allowed octave offsets before scoring. A constant transposition/key shift can similarly be estimated once per phrase/performance, then scored separately from contour error. This should be explicitly surfaced in the score: a singer who is consistently in another key is different from one who changes key throughout the phrase.

### Python libraries to investigate

| Library | Useful for | Notes to evaluate |
| --- | --- | --- |
| [`librosa`](https://librosa.org/) | audio loading, features, onset/beat tools, DTW, visualizations | Excellent exploratory toolkit; inspect pitch-tracking options and their behavior on vocals. |
| [`torchcrepe`](https://github.com/maxrmorrison/torchcrepe) | neural CREPE pitch estimation | Strong F0 candidate; assess runtime and confidence handling. |
| [`crepe`](https://github.com/marl/crepe) | original CREPE pitch tracker | A useful baseline/reference for neural pitch tracking. |
| [`parselmouth`](https://parselmouth.readthedocs.io/) | Praat pitch and voice analysis from Python | Mature acoustic-analysis workflows; compare its pitch settings to neural methods. |
| [`pyin`](https://librosa.org/doc/latest/generated/librosa.pyin.html) | probabilistic YIN F0 estimation via librosa | Good classical baseline with voiced probabilities. |
| [`mir_eval`](https://craffel.github.io/mir_eval/) | music-information-retrieval evaluation metrics | Helpful for evaluating melody extraction/alignment rather than inventing metrics immediately. |
| [`music21`](https://www.music21.org/) | MIDI, notes, symbolic music | Useful if MIDI/score is the chosen reference format. |
| [`numpy`](https://numpy.org/), [`scipy`](https://scipy.org/), [`pandas`](https://pandas.pydata.org/) | numerical experiments and result tables | Foundation tools, not a scoring policy. |
| [`matplotlib`](https://matplotlib.org/) / [`plotly`](https://plotly.com/python/) | pitch/alignment diagnostics | Visual inspection will uncover many false conclusions early. |

## Lyric accuracy

Speech-to-text is a reasonable baseline, but singing recognition is not as straightforward as normal speech recognition. Sustained vowels, accompaniment, stylized pronunciation, repeated words, and timing all make generic ASR less reliable.

### Compare at the word level

Normalize both expected and recognized text consistently (case, punctuation, contractions, optional filler words). Then calculate word error rate (WER: substitutions + deletions + insertions divided by reference words) or a related weighted measure. Keep the word alignment, not only a single percentage, so the prototype can show what was missed.

A more controlled alternative is **forced alignment**: give the system the expected lyric text and locate it in the audio. This can be preferable when the song is known, but still needs testing on sung vocals. A hybrid experiment—ASR transcript plus alignment to expected lyrics—may reveal which failure modes matter.

### Python libraries/services to investigate

| Tool | Useful for | Notes to evaluate |
| --- | --- | --- |
| [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) | local Whisper transcription | Practical local baseline; test specifically on singing and relevant languages. |
| [`openai-whisper`](https://github.com/openai/whisper) | baseline Whisper implementation | Useful for comparison and understanding model behavior. |
| [`whisperX`](https://github.com/m-bain/whisperX) | Whisper transcription plus word timestamps/alignment | Investigate whether its alignment models work adequately for the target singing style. |
| [`Montreal Forced Aligner`](https://montreal-forced-aligner.readthedocs.io/) | forced alignment | Mature alignment option; acoustic models may need careful evaluation for singing. |
| [`jiwer`](https://jitsi.github.io/jiwer/) | WER and text transforms | Makes transcript normalization and error reporting reproducible. |
| [`rapidfuzz`](https://rapidfuzz.github.io/RapidFuzz/) | fuzzy text matching | Useful for exploratory partial/phonetic-ish matching, not a replacement for word alignment. |
| [`phonemizer`](https://bootphon.github.io/phonemizer/) | text-to-phoneme conversion | Worth exploring if word spelling is too brittle and phoneme-level scoring is desired. |

For accompaniment-heavy recordings, also investigate vocal/source separation before transcription:

- [`Demucs`](https://github.com/facebookresearch/demucs)
- [`Spleeter`](https://github.com/deezer/spleeter)

Separation introduces artifacts, so evaluate the transcription and pitch results both with and without it.

## Reference-data options

Prefer the simplest reliable reference source for an initial prototype:

1. **Curated MIDI/notes plus timestamped lyrics** — best control and easiest pitch comparison.
2. **Isolated reference vocal** — enables an audio-derived contour but needs its own pitch extraction/alignment.
3. **Full mixed song** — most convenient to obtain, but makes vocal melody extraction and ASR much harder.

Use short public-domain, self-created, or properly licensed material while prototyping. Song audio, lyrics, and derived recordings can all have rights and privacy implications.

## Evaluation plan

A score is only useful if it matches human judgment. Build a small test set with several singers, phrases, recording conditions, and deliberately varied performances (in tune, flat/sharp, octave down, wrong words, humming, silence, and off-time). Ask humans to rate melody and lyric performance separately. Compare candidate metrics with those ratings before defining a 0–100 mapping.

For every experiment, record:

- audio conditions and reference source;
- pitch extractor/model and settings;
- alignment method and constraints;
- lyric recognizer/alignment and normalization rules;
- raw metrics and final component scores;
- human rating and observed failure cases.

## Deliberately undecided implementation choices

This README does not select a framework, package manager, audio interface, model, database, score weighting, or final scoring formula. Those should be proposed, tested against the questions above, and approved before they become repository implementation decisions.
