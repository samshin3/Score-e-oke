# Score-e-oke

An audio signal-processing and scoring engine in Python that objectively evaluates karaoke performances out of **100**. Given a singer's isolated vocal recording and a reference track, `Score-e-oke` automatically synchronizes the two recordings and grades the performance across **melody**, **tempo**, and **lyrics**.

---

## Architecture & Pipeline

```text
[Singer Audio] ──► Demucs (htdemucs) ──► Isolated Singer Vocals ──┐
                                                                  ├──► Automatic Alignment (SciPy Cross-Correlation)
[Reference Song] ─► Demucs (htdemucs) ─► Isolated Ref Vocals    ──┘              │
                                                                                 ▼
                                         ┌────────────────────────┬──────────────┴─────────────┐
                                         ▼                        ▼                            ▼
                                 score_melody()            score_tempo()               score_lyrics()
                             pYIN F0 -> MIDI +         Onset Detect +              ASR Transcript vs.
                             Octave Shift (±12)        2-Pointer Matching          LRCLIB Ground Truth
                                  (40% weight)             (40% weight)                (20% weight)
                                         └────────────────────────┴──────────────┬─────────────┘
                                                                                 ▼
                                                             Composite Karaoke Score (0–100)
```

---

## Scoring Methodology (V1)

See [`SCORE-V1.md`](SCORE-V1.md) for the full design specification.

| Component | Weight | Method | Key Details |
| :--- | :---: | :--- | :--- |
| **Alignment** | — | `get_offset()` | Resamples audio to 22,050 Hz, computes zero-mean unit-variance onset-strength envelopes, and finds the global lag (`±10 s` window) via `scipy.signal.correlate`. |
| **Melody** | **40%** | `score_melody()` | Extracts voiced $F_0$ via `librosa.pyin` (`65.4–1046.5 Hz`, `voiced_prob > 0.35`), converts to fractional MIDI, aligns frames via `np.searchsorted` (`±50 ms`), selects the optimal octave shift (`-12`, `0`, `+12` semitones) by median error, and scores `(6 - clip(|diff|, 0, 6)) / 6`. |
| **Tempo** | **40%** | `score_tempo()` | Detects vocal onsets (`librosa.onset.onset_detect`), pairs chronological onsets via a two-pointer scan (`±200 ms`), and buckets absolute deltas into rhythm-game tiers: **Perfect** (`< 80 ms`, `1.0`), **Good** (`< 150 ms`, `0.6`), and **Bad** (`>= 150 ms`, `0.0`). |
| **Lyrics** | **20%** | `score_lyrics()` | Normalizes punctuation, whitespace, casing, and Unicode/Cyrillic homoglyphs, then compares ground-truth lyrics to the singer's ASR transcript with `difflib.SequenceMatcher`—ignoring `insert` blocks (ad-libs/scatting) and awarding character-level partial credit on `replace` blocks. |

$$\text{Final Score} = \text{round}\big((0.40 \times \text{Melody} + 0.40 \times \text{Tempo} + 0.20 \times \text{Lyrics}) \times 100,\; 2\big)$$

---

## Usage

### 1. Isolate Vocals (Pre-processing)
Audio files are excluded from this repository. Before scoring, isolate vocals from both your reference track and recording with [Demucs](https://github.com/facebookresearch/demucs):

```bash
python -m demucs.separate --two-stems vocals -n htdemucs path/to/song.mp3
python -m demucs.separate --two-stems vocals -n htdemucs path/to/recording.wav
```

### 2. Run the Scoring Functions
```python
import librosa
from scorer import score_melody, score_tempo, score_lyrics

singer_y, singer_sr = librosa.load("separated/htdemucs/recording/vocals.wav")
ref_y, ref_sr = librosa.load("separated/htdemucs/song/vocals.wav")

melody_scores, pitch_diffs, matched_times, key_adj = score_melody(
    singer_y, singer_sr, ref_y, ref_sr
)
tempo_counts, matched_deltas, singer_extra, missed_ref = score_tempo(
    singer_y, singer_sr, ref_y, ref_sr
)
lyrics_ratio = score_lyrics(reference_lyrics_text, singer_asr_transcript)

melody_ratio = float(melody_scores.mean()) if len(melody_scores) > 0 else 0.0
tempo_ratio = (
    (tempo_counts[0] + tempo_counts[1] * 0.6) / len(matched_deltas)
    if len(matched_deltas) > 0
    else 0.0
)
final_score = round((0.4 * melody_ratio + 0.4 * tempo_ratio + 0.2 * lyrics_ratio) * 100, 2)
```

---

## Example Output

Sample evaluation run on a full vocal singalong recording (*Laufey – From The Start*, 170 s):

```text
Melody Accuracy (40%): 89.86%   (3,805 matched voiced frames, -12 semitone octave shift)
Tempo Accuracy  (40%): 81.70%   (197 Perfect / 57 Good / 29 Bad across 283 matched onsets)
Lyrics Accuracy (20%): 91.72%
------------------------------------------------------------
Final Karaoke Score  : 86.97 / 100
```

---

## Repository Structure

* [`scorer.py`](scorer.py) — Core scoring engine (`get_offset`, `midify`, `score_melody`, `score_tempo`, `score_lyrics`).
* [`SCORE-V1.md`](SCORE-V1.md) — Detailed breakdown of the V1 scoring design and assumptions.

## Current Scope & Limitations

* Designed for English vocals; does not yet explicitly model expressive techniques such as vibrato or melodic percussion (scatting, humming, yodeling).
* Assumes a roughly constant playback/recording delay within `±10 s` (no dynamic time warping for variable tempo drift).
