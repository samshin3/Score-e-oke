# Score-e-oke

A personal Python prototype for scoring karaoke performances out of 100. A performance is recorded from a live microphone while a backing track plays. The prototype retains the user's recording and lyrics; its source song is currently an MP3 obtained for personal experimentation only.

The score has three components:

1. **Melody accuracy:** whether the sung pitch follows the original vocal melody and remains stable.
2. **Lyric accuracy:** whether the expected lyrics are sung rather than merely hummed.
3. **Tempo accuracy:** whether vocal phrases and notes begin at the intended moments in the song.

The intended output is a single number. Internally, the components and their diagnostic data should remain separate until their scoring behavior is validated. The weighting that produces the final 100-point score is deliberately not selected yet.

## Current sample material

The repository currently contains:

- `Y2Mate.is - Laufey - From The Start Official Music Video.mp3`: the full original-song mix, used as the reference source.
- `Sample singalong.m4a`: a performance recording containing the user's voice and the backing track.

Both are *mixed* recordings. Neither file directly provides a clean vocal melody, so the immediate problem is vocal isolation followed by pitch extraction. The original-song vocal, not the instrumental backing, is the melody reference.

> The source recording and lyrics are copyrighted material. Keeping this strictly personal is different from having the rights to distribute it, build a product around it, or publish derived assets. A future product needs licensed music/lyrics or user-provided/licensed reference material.

## Decisions already made

| Topic | Direction |
| --- | --- |
| Input | Live microphone plus backing track; retain a record of the full song. |
| Reference goal | An isolated original vocal or a pitch contour derived from it. |
| Granularity | Calculate internal results by lyric line; use their variation when producing the total. |
| User feedback | Final number only. |
| Tolerance | Accept a consistent one-octave-up or one-octave-down performance so singers can use a comfortable range. |
| Stored data | User singing and lyrics. |

## Recommended first milestone: melody only

Do not begin with live scoring or a final `/100` formula. First prove that the two existing files produce a credible **offline melody comparison** for a few vocal lines. The output of that milestone should be an inspectable chart and raw data, not a user-facing score.

### 1. Create isolated-vocal candidates

Run source separation on **each** recording, saving the resulting stems outside Git. [`Demucs`](https://github.com/facebookresearch/demucs) is the first library/tool to evaluate; its `htdemucs` model produces a `vocals` stem and accompaniment stems. [`Spleeter`](https://github.com/deezer/spleeter) is a useful comparison point, but not necessarily a required dependency.

Expected artifacts:

```text
reference mix       -> reference vocals + reference accompaniment
singalong mix       -> singer-vocals candidate + accompaniment/leakage
```

Listen to both vocal stems before trusting any analysis. Separation mistakes—instrumental notes in a vocal stem, reverb, or a missing quiet vocal—become false pitch measurements.

Because the singalong contains the same backing track, a later experiment can also align the two mixes and subtract a gain-adjusted backing signal before pitch extraction. It can yield a cleaner singer signal than generic separation, but codec delay, room acoustics, playback volume, and microphone capture make subtraction fragile. Treat it as an experiment after the Demucs baseline works.

### 2. Align the performance to the reference song

The singer will start at a different time and may drift. Find a coarse global offset using the backing/accompaniment content, then refine at lyric-line boundaries. For the first test, manually specifying the start/end time of three matching lines is entirely acceptable and is easier to debug than automatic alignment.

Only then compare matching reference and singer time ranges. Avoid unconstrained dynamic time warping (DTW) initially: it can make poor timing appear accurate. If timing tolerance is later desired, evaluate constrained DTW and preserve a timing penalty.

Useful tools to investigate:

- [`librosa`](https://librosa.org/): loading, resampling, chroma/onset features, cross-correlation helpers, constrained DTW, and plots.
- [`numpy`](https://numpy.org/) / [`scipy`](https://scipy.org/): offset estimation and numerical work.

### 3. Extract a pitch contour from each vocal candidate

Pitch extraction estimates fundamental frequency (F0) at regular time intervals, typically every 5–20 ms. Run the same extractor/settings on the reference-vocal and singer-vocal stems.

Start by comparing these alternatives on the sample files:

| Library | Why explore it |
| --- | --- |
| [`torchcrepe`](https://github.com/maxrmorrison/torchcrepe) | Neural CREPE F0 tracker; a strong first candidate for singing. |
| [`librosa.pyin`](https://librosa.org/doc/latest/generated/librosa.pyin.html) | Classical, confidence-aware baseline that is easy to plot alongside CREPE. |
| [`parselmouth`](https://parselmouth.readthedocs.io/) | Python access to Praat pitch analysis; useful independent baseline. |
| [`mir_eval`](https://craffel.github.io/mir_eval/) | Standard MIR-oriented melody evaluation utilities. |

Start with a conservative vocal F0 range (for example, `C2`–`C6`) and inspect the results. Explore dynamically adjusted `pyin` minimum and maximum frequencies later: the range may need to accommodate the reference melody plus an allowed octave-up/down performance while remaining narrow enough to reduce octave-tracking errors. This is an experiment to validate, not a fixed setting.

The desired representation is a small, versioned data artifact rather than another audio file. For every analysis frame, retain at least:

```text
time_seconds, f0_hz, voiced, confidence, source
```

`source` identifies `reference` or `singer`. CSV is convenient for inspection; NumPy/Parquet can later be chosen for efficient storage. Keep unvoiced frames as unvoiced—do not convert silence/consonants to a made-up pitch.

Convert F0 to a logarithmic musical scale for comparison:

```text
midi_note = 69 + 12 * log2(f0_hz / 440)
cents_error = 100 * (singer_midi_note - reference_midi_note)
```

A plot of time against MIDI note (or cents), with the two contours overlaid, is the key early validation artifact. Inspect it before creating any score.

### 4. Apply the octave policy explicitly

Octave acceptance should not mean accepting arbitrary pitch errors. For each line (or, preferably, each whole performance), test the allowed fixed offsets `-12`, `0`, and `+12` semitones and choose the one with the lowest robust pitch error across confident, overlapping voiced frames. Record the chosen offset. A performer who stays an octave down can therefore score highly; a performer who alternates octaves will still have a large error.

This is a proposed policy to validate on recordings, not a finalized scoring rule. Key/transposition tolerance is out of scope for the first milestone.

### 5. Evaluate melody measures before mapping them to points

For matching, confident, voiced frames after octave adjustment, calculate and inspect:

- median absolute pitch error in cents (robust central accuracy);
- percentage of frames within 50 cents and within 100 cents;
- signed median error (consistent sharpness/flatness);
- pitch-error spread (consistency);
- voiced coverage (whether melody was actually sung).

Mean and standard deviation can be included as diagnostics, but they are not sufficient by themselves: brief tracking failures and octave errors distort them heavily. Use the sample performance to decide whether the contour visually and musically agrees with intuition before proposing a conversion to points.

### Suggested artifact layout (not yet an implementation decision)

```text
local_data/                 # ignored recordings and generated stems
  reference/
  performance/
analysis/
  reference_pitch.csv
  singer_pitch.csv
  line_boundaries.csv
  comparison_plots/
```

Generated stems, recordings, and analysis results can be large and may contain personal/copyrighted material. Keep them ignored or store them outside the repository. The current `.gitignore` already ignores common audio formats.

## Tempo accuracy: third milestone

Tempo accuracy is distinct from melody accuracy. A singer can sing the right pitches but start notes early or late; conversely, a singer can be on time but out of tune. For this project, tempo should initially mean **timing against the expected vocal melody**, not merely whether the performer matches the backing track's generic beat.

### Proposed measurement plan

1. Apply only the coarse, constant recording-start offset established from the shared backing track. This corrects microphone/playback delay; it must not erase performance timing differences.
2. Work one lyric line at a time and create reference vocal-onset events: the starts of notes, syllables, or voiced regions in the original vocal. Create equivalent singer-onset events.
3. Match each singer onset to a nearby expected onset within a limited time window, retaining unmatched events as missed or extra starts.
4. Inspect median absolute onset offset, early/late bias, onset-offset spread, percentage within a chosen tolerance, and missed/extra onset counts. Note-duration differences can be explored as a later metric.
5. Validate the measures using intentionally early, late, rushed, and delayed recordings before mapping them to points.

[`librosa.onset.onset_strength`](https://librosa.org/doc/latest/generated/librosa.onset.onset_strength.html) and [`librosa.onset.onset_detect`](https://librosa.org/doc/latest/generated/librosa.onset.onset_detect.html) are useful first tools. Onsets from a separated vocal stem can be noisy, especially for soft vocal attacks, so inspect them alongside the waveform, spectrogram, pitch contour, and known lyric-line boundaries. `librosa` beat tracking can provide backing-track context, but vocal onset timing is the primary reference for this score.

Do not use unconstrained DTW to calculate tempo accuracy: its purpose is to warp time, so it can turn an early/late performance into an apparently aligned one. If constrained DTW is used to support melody comparison, retain the original timestamps and calculate tempo measures before or independently of that warping.

## Lyric accuracy: fourth milestone

Lyrics are not quite a simple speech-to-text problem: sung vowels are extended, pronunciations are stylized, and accompaniment leaks into the microphone. Since the expected song is known, compare recognized/aligned words with the expected lyric line, retaining the word alignment and not only a final percentage.

Recommended experiments:

1. Prepare the expected lyrics, divided into the same timestamped lines used for melody.
2. Transcribe the separated singer-vocal candidate with [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) or [`openai-whisper`](https://github.com/openai/whisper).
3. Test word timestamps/alignment with [`whisperX`](https://github.com/m-bain/whisperX) and, separately, forced alignment through [`Montreal Forced Aligner`](https://montreal-forced-aligner.readthedocs.io/).
4. Normalize both texts consistently, then use [`jiwer`](https://jitsi.github.io/jiwer/) to inspect word error rate and substitutions/deletions/insertions per line.
5. If spelling-level WER is too harsh for singing, investigate phoneme-level comparison with [`phonemizer`](https://bootphon.github.io/phonemizer/). This is a later policy decision, not an automatic improvement.

A hum should result in weak/no recognized word alignment and therefore a low lyric component, even if its melody is good.

## Validation and future scoring

Collect short examples deliberately representing: accurate singing, flat/sharp singing, a stable octave-down performance, octave switching, on-time and deliberately early/late phrases, humming, wrong lyrics, silence, and varying recording conditions. For each, retain the stem quality, alignment, pitch plot, raw melody measures, onset timing measures, transcript/alignment, and a human judgment of all three components.

Only after this set exists should the project decide:

- how melody, lyric, and tempo components are weighted into 100 points;
- thresholds and penalties for missed notes, early/late timing, and unvoiced sections;
- whether line-score variance affects the total and how;
- real-time versus after-recording processing;
- a package manager, UI/audio library, model versions, and data storage format.

No framework, final model, or scoring formula has been selected in this README. Each should be proposed and approved before code is added.
