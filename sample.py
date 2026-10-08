"""Align one vocal line and compare its raw pYIN pitch contour.

This is an exploratory melody-comparison script, not a final scoring formula.
Run it from the repository root after generating Demucs stems:

    ./env/bin/python sample.py

Set LINE_START_SECONDS and LINE_END_SECONDS to a matching lyric line in the
original song's timeline before relying on the results.
"""

from pathlib import Path

import librosa
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import correlate, correlation_lags


REFERENCE_MIX = Path("Sample Song.mp3")
SINGER_MIX = Path("Sample singalong.mp3")
REFERENCE_VOCALS = Path("separated/htdemucs/Sample Song/vocals.wav")
SINGER_VOCALS = Path("separated/htdemucs/Sample singalong/vocals.wav")

SAMPLE_RATE = 22_050
HOP_LENGTH = 512
FMIN = librosa.note_to_hz("C2")
FMAX = librosa.note_to_hz("C6")
MIN_CONFIDENCE = 0.35
MAX_RECORDING_DELAY_SECONDS = 10
MAX_FRAME_TIME_DIFFERENCE_SECONDS = 0.05

# Change these to the start/end of one matching lyric line in the ORIGINAL song.
LINE_START_SECONDS = 0.0
LINE_END_SECONDS = 15.0


def onset_envelope(path: Path) -> np.ndarray:
    """Create a normalized onset envelope for coarse backing-track alignment."""
    audio, sample_rate = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    envelope = librosa.onset.onset_strength(
        y=audio,
        sr=sample_rate,
        hop_length=HOP_LENGTH,
    )
    return (envelope - np.mean(envelope)) / (np.std(envelope) + 1e-8)


def estimate_singer_delay() -> float:
    """Return delay in seconds; positive means singer recording starts later."""
    reference_onsets = onset_envelope(REFERENCE_MIX)
    singer_onsets = onset_envelope(SINGER_MIX)

    similarity = correlate(singer_onsets, reference_onsets, mode="full")
    lags = correlation_lags(
        len(singer_onsets), len(reference_onsets), mode="full"
    )

    max_lag_frames = int(MAX_RECORDING_DELAY_SECONDS * SAMPLE_RATE / HOP_LENGTH)
    plausible = np.abs(lags) <= max_lag_frames
    best_lag = lags[plausible][np.argmax(similarity[plausible])]
    return best_lag * HOP_LENGTH / SAMPLE_RATE


def extract_pitch(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return time, fractional MIDI pitch, voiced flag, and pYIN confidence."""
    audio, sample_rate = librosa.load(path, sr=SAMPLE_RATE, mono=True)
    f0, voiced, confidence = librosa.pyin(
        audio,
        fmin=FMIN,
        fmax=FMAX,
        sr=sample_rate,
        frame_length=2048,
        hop_length=HOP_LENGTH,
    )
    times = librosa.times_like(f0, sr=sample_rate, hop_length=HOP_LENGTH)
    return times, librosa.hz_to_midi(f0), voiced, confidence


def closest_time_pairs(
    reference_times: np.ndarray,
    reference_midi: np.ndarray,
    singer_times: np.ndarray,
    singer_midi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair reference frames with the closest singer frame in a strict time window."""
    right = np.searchsorted(singer_times, reference_times)
    right = np.clip(right, 0, len(singer_times) - 1)
    left = np.clip(right - 1, 0, len(singer_times) - 1)

    singer_indices = np.where(
        np.abs(singer_times[left] - reference_times)
        <= np.abs(singer_times[right] - reference_times),
        left,
        right,
    )
    time_difference = singer_times[singer_indices] - reference_times
    matched = np.abs(time_difference) <= MAX_FRAME_TIME_DIFFERENCE_SECONDS

    return (
        reference_midi[matched],
        singer_midi[singer_indices][matched],
        time_difference[matched],
    )


def main() -> None:
    delay_seconds = estimate_singer_delay()
    print(f"Estimated recording delay: {delay_seconds:+.3f} seconds")

    og_times, og_midi, og_voiced, og_confidence = extract_pitch(REFERENCE_VOCALS)
    evil_times, evil_midi, evil_voiced, evil_confidence = extract_pitch(SINGER_VOCALS)

    # Put singer timestamps in the original-song timeline before matching.
    aligned_evil_times = evil_times - delay_seconds

    og_valid = og_voiced & np.isfinite(og_midi) & (og_confidence >= MIN_CONFIDENCE)
    evil_valid = evil_voiced & np.isfinite(evil_midi) & (evil_confidence >= MIN_CONFIDENCE)

    og_line = og_valid & (og_times >= LINE_START_SECONDS) & (og_times <= LINE_END_SECONDS)
    evil_line = (
        evil_valid
        & (aligned_evil_times >= LINE_START_SECONDS)
        & (aligned_evil_times <= LINE_END_SECONDS)
    )

    reference_times = og_times[og_line]
    reference_midi = og_midi[og_line]
    singer_times = aligned_evil_times[evil_line]
    singer_midi = evil_midi[evil_line]

    if len(reference_midi) == 0 or len(singer_midi) == 0:
        raise SystemExit("No confident voiced frames found in the configured line.")

    reference_paired, singer_paired, time_differences = closest_time_pairs(
        reference_times, reference_midi, singer_times, singer_midi
    )

    # A single allowed octave offset applies to the complete line.
    octave_shift, cents_error = min(
        (
            (shift, 100 * (singer_paired + shift - reference_paired))
            for shift in (-12, 0, 12)
        ),
        key=lambda candidate: np.median(np.abs(candidate[1])),
    )

    print(f"Matched frames: {len(cents_error)}")
    print(f"Chosen octave adjustment: {octave_shift:+d} semitones")
    print(f"Median absolute pitch error: {np.median(np.abs(cents_error)):.1f} cents")
    print(f"Mean absolute pitch error: {np.mean(np.abs(cents_error)):.1f} cents")
    print(f"Signed median pitch error: {np.median(cents_error):.1f} cents")
    print(f"Median frame-time difference: {np.median(time_differences) * 1000:.1f} ms")

    plt.figure(figsize=(16, 5))
    plt.scatter(reference_times, reference_midi, s=3, label="Original vocal")
    plt.scatter(
        singer_times,
        singer_midi + octave_shift,
        s=3,
        label="Singer vocal (aligned and octave-adjusted)",
    )
    plt.xlim(LINE_START_SECONDS, LINE_END_SECONDS)
    plt.xlabel("Original-song time (seconds)")
    plt.ylabel("Pitch (fractional MIDI note)")
    plt.title("Pitch contour comparison for one lyric line")
    plt.grid(alpha=0.25)
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
