# Score V1

The main scoring algorithms live in `scorer.py`. The current iteration is designed for English songs and does not explicitly model nuanced vocal techniques such as vibrato or melodic percussion (scatting, humming, yodeling, etc.). The scoring system is broken down into three main components:

- **Melody** — Does the sung pitch follow the original song?
- **Tempo** — Are vocal events delivered on time?
- **Lyrics** — Are the correct words being sung?

## Pre-processing
Both the reference song and the singer's recording are passed through `demucs` (`htdemucs`) to isolate vocals. The isolated vocal tracks are loaded with `librosa` and time-aligned using normalized onset-strength envelope cross-correlation (`get_offset`), which estimates constant recording/playback delay within `±10 s`.

### Octave alignment
Before scoring pitch error, `score_melody` evaluates candidate octave shifts (`-12`, `0`, `+12` semitones) against the unshifted pitch deltas and selects the shift that minimizes the absolute median difference. This accounts for differences in vocal range across singers so singing an octave higher or lower is not penalized, while singing off-key still is.

## Melody
`librosa.pyin` extracts fundamental frequencies ($F_0$) across the human vocal range (`65.4 Hz`–`1046.5 Hz`), filters for confident voiced frames (`voiced_prob > 0.35`), and converts them to fractional MIDI values. Passing these MIDI values into a DAW such as GarageBand confirms that the extracted contour lines up closely with the reference melody.

After shifting singer timestamps by the estimated offset, each singer frame is paired with its nearest reference frame within `±50 ms`, and unmatched frames are discarded. Each matched frame's absolute MIDI pitch error is clipped to `[0, 6]` semitones (half an octave, since octave shifts are already normalized) and converted to a per-frame score:

```text
(6 - clip(abs(melodic_diff), 0, 6)) / 6
```

The mean across all matched frames gives the final melody score in `[0.0, 1.0]`.

## Tempo
Taking inspiration from *osu!* and similar rhythm games, matched vocal onsets (`±200 ms` pairing window) are grouped into three timing tiers based on absolute delta:

- **Perfect:** `< 80 ms` (weight `1.0`)
- **Good / Okay:** `80 ms – 150 ms` (weight `0.6`)
- **Bad:** `>= 150 ms` (weight `0.0`)

Calculation:
```text
(# Perfect + # Good * 0.6) / # matched onsets
```
This produces a tempo accuracy score between `0.0` and `1.0`.

## Lyrics
Both the ground-truth lyrics and the singer's ASR transcript are sanitized (removing punctuation, normalizing whitespace/casing, and converting Unicode/Cyrillic homoglyphs to ASCII). `difflib.SequenceMatcher` opcodes are then evaluated:

- `insert` blocks are ignored so ad-libs and vocal percussion do not penalize the singer.
- `equal` and `delete` blocks are scored at the word-sequence level.
- `replace` blocks are scored pairwise at the character level via `SequenceMatcher.ratio()`, granting partial credit for close pronunciations or ASR approximations (e.g., `"start"` vs. `"stars"`).

## Final score calculation
The final `/100` score is a weighted average of the three components:

- **Melody:** 40%
- **Tempo:** 40%
- **Lyrics:** 20%
