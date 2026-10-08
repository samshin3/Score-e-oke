# Score-e-oke

A personal Python prototype for scoring karaoke performances out of 100. A singer performs with a backing track; the prototype compares the recording against a prepared reference song.

The final score will combine three independently evaluated components:

1. **Melody accuracy** — whether the sung pitch follows the reference melody.
2. **Tempo accuracy** — whether vocal events occur at the intended time.
3. **Lyric accuracy** — whether the expected words are sung rather than only hummed.

The component weights and final `/100` formula are intentionally undecided.

## Project data

Audio inputs, generated vocal stems, MIDI exports, and recordings are local experiment data and are ignored by Git. Keep input audio under a local data directory (the current prototype uses `mp3_files/`), and generate separated stems locally with Demucs.

`line_boundaries.csv` contains reference-song lyric-line start/end times. These boundaries are useful for plots, debugging, lyric work, and tempo work; they are not the intended basis for melody-consistency buckets.

Use only audio and lyrics you are permitted to use. Personal prototype use does not grant distribution or product rights.

## Milestone 1 — Melody scorer

Build and validate an offline melody scorer before creating live input, a UI, or a final score.

### Methodology

```text
reference mix + singer recording
→ separate vocal candidates
→ align singer and reference timelines
→ estimate F0 for both vocal signals
→ retain confident voiced frames
→ convert F0 to fractional MIDI notes
→ apply one allowed octave adjustment
→ compare aligned pitch frames in cents/semitones
→ inspect and validate melody metrics
```

1. **Create vocal candidates.** Use [Demucs](https://github.com/facebookresearch/demucs) to obtain vocal stems from the reference and singer recordings. Listen to the stems: backing-track leakage, reverb, or missing vocals will produce incorrect pitch estimates.
2. **Align recording starts.** The shared backing track can provide a coarse constant delay. Compare normalized [`librosa.onset.onset_strength`](https://librosa.org/doc/latest/generated/librosa.onset.onset_strength.html) envelopes with `scipy.signal.correlate`, then shift the singer timestamps into the reference-song timeline. This corrects recording/playback delay; it must not silently correct the singer's tempo.
3. **Estimate F0.** Run [`librosa.pyin`](https://librosa.org/doc/latest/generated/librosa.pyin.html) on both vocal candidates with the same analysis settings. Start with a vocal range such as `C2`–`C6`, then investigate dynamically adjusted bounds that still cover the permitted octave range without inviting octave-tracking errors. [`torchcrepe`](https://github.com/maxrmorrison/torchcrepe) and [`parselmouth`](https://parselmouth.readthedocs.io/) are useful comparison baselines.
4. **Filter pitch frames.** Retain frames only when F0 is finite, pYIN marks them voiced, and `voiced_prob` meets an experimentally chosen threshold. Silence, breaths, and consonants do not have a reliable pitch and should not be converted into pitch errors.
5. **Represent pitch musically.** Preserve F0 in Hz for diagnostics, but compare the fractional MIDI-note values derived from it:

   ```text
   midi_note = 69 + 12 * log2(f0_hz / 440)
   cents_error = 100 * (singer_midi - reference_midi)
   ```

6. **Match corresponding frames.** Work in matching time ranges and pair a singer frame with the closest reference frame only inside a strict time window. Do not choose a frame because it has a similar pitch; repeated notes elsewhere in the song would then be incorrectly matched. Constrained DTW is a future experiment for phrase-duration variation, but unrestricted DTW must not hide tempo mistakes.

### Current octave policy

Apply **one fixed octave adjustment for the complete performance**, not an adjustment based on the first observed note and not a per-frame adjustment.

Test only these candidates:

```text
-12 semitones, 0 semitones, +12 semitones
```

For each candidate, calculate a robust pitch-error measure across all matched frames. Select the candidate with the smallest result, record it, and use it for the entire melody comparison. This accepts a consistently octave-down or octave-up singer while still penalizing a performer who jumps octaves throughout the song.

Key/transposition tolerance is not part of the current policy. A constant shift such as two semitones is a future decision and must not be conflated with octave tolerance.

### Melody measures to validate

The scorer should retain raw measurements and plots before any mapping to points.

- **Overall pitch/register:** use the median signed pitch difference to describe the singer's overall pitch bias after the selected octave adjustment.
- **Overall accuracy:** inspect median absolute pitch error in cents, mean absolute error, and the percentage of frames within chosen cent tolerances.
- **Consistency:** calculate pitch-error standard deviation **bucketed by the expected reference key/note over the full song**. For example, collect every frame whose reference pitch belongs to a particular rounded MIDI note, then measure the spread of the singer's pitch error in that bucket. Do not define these consistency buckets from lyric lines.
- **Coverage:** measure how often the reference expects a confident voiced pitch but the singer provides no credible pitch.

A signed mean alone is not an accuracy score: sharp and flat errors can cancel. Robust absolute-error measures and per-note variability are both needed.

### Useful inspection artifacts

- overlay of reference and aligned singer fractional-MIDI contours;
- pitch error against reference-song time, coloured by lyric line for debugging;
- voiced probability and F0 plots alongside the vocal audio;
- selected octave adjustment and raw per-note consistency buckets.

MIDI exports are useful for hearing and visually inspecting an estimated melody in a DAW. They require smoothing and note segmentation, so they are not the source data for scoring; use raw fractional pYIN pitch values for comparisons.

## Milestone 2 — Tempo accuracy

Tempo accuracy is separate from tuning. A singer may sing the correct pitch late, or an incorrect pitch exactly on time.

1. Apply only the coarse recording-start offset from Milestone 1.
2. Identify expected vocal onsets (note, syllable, or voiced-region starts) in the reference and comparable events in the singer recording.
3. Match nearby events within a limited window; retain missed and extra events.
4. Evaluate onset offset, early/late bias, onset-offset spread, tolerance coverage, and eventually note-duration differences.

[`librosa.onset.onset_detect`](https://librosa.org/doc/latest/generated/librosa.onset.onset_detect.html) is a starting point. Vocal onsets in separated stems can be noisy, so validate them against spectrograms and the timestamped lyric lines. Do not use unconstrained DTW for tempo scoring because time warping removes the timing errors this component is intended to measure.

## Milestone 3 — Lyric accuracy

Singing recognition is harder than ordinary speech-to-text: vowels are sustained, pronunciation is stylized, and accompaniment may leak into the microphone.

1. Prepare expected lyrics using the reference line boundaries.
2. Test local transcription with [faster-whisper](https://github.com/SYSTRAN/faster-whisper) or [Whisper](https://github.com/openai/whisper).
3. Evaluate word timing/alignment with [WhisperX](https://github.com/m-bain/whisperX) and forced alignment with [Montreal Forced Aligner](https://montreal-forced-aligner.readthedocs.io/).
4. Normalize expected and recognized text consistently, then inspect word errors with [jiwer](https://jitsi.github.io/jiwer/).

A melody hummed without lyrics may receive a strong melody result but should receive a weak lyric result.

## Validation before final scoring

Collect examples of accurate singing, sharp/flat singing, stable octave shifts, octave changes, early/late phrases, humming, wrong lyrics, silence, and varied recording conditions. Compare raw metrics with human judgments of melody, tempo, and lyrics separately.

Only after validation should the project select component weights, point mappings, timing tolerances, missed-note penalties, real-time processing, and storage/UI choices.
