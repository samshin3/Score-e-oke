import librosa
import numpy as np
from numpy.typing import ArrayLike
from scipy.signal import correlate, correlation_lags

BASE_MIN = 65.4
BASE_MAX = 1046.5
VOICED_THRESHOLD = 0.35
ALIGNMENT_SR = 22_050
ALIGNMENT_HOP_LENGTH = 512
MAX_DELAY_SECONDS = 10

def _normalized_onset_envelope(y: np.ndarray, sr: int | float) -> np.ndarray:
    """Return a zero-mean, unit-variance onset-strength envelope for audio.

    Args:
        y: Audio time series.
        sr: Sampling rate of ``y``.

    Returns:
        Normalized onset-strength envelope array.
    """
    envelope = librosa.onset.onset_strength(
        y=y, sr=sr, hop_length=ALIGNMENT_HOP_LENGTH
    )
    return (envelope - np.mean(envelope)) / (np.std(envelope) + 1e-8)

def get_offset(
    singer_y: np.ndarray,
    singer_sr: int | float,
    ref_y: np.ndarray,
    ref_sr: int | float,
) -> float:
    """Estimate the singer recording's constant delay relative to a reference.

    A positive result means the singer recording starts later than the reference.
    The audio inputs should share recognisable backing-track/onset content.

    Args:
        singer_y: Singer audio time series.
        singer_sr: Sampling rate of ``singer_y``.
        ref_y: Reference audio time series.
        ref_sr: Sampling rate of ``ref_y``.

    Returns:
        Estimated delay in seconds of the singer recording relative to the reference.
    """
    singer = _normalized_onset_envelope(singer_y, singer_sr)
    reference = _normalized_onset_envelope(ref_y, ref_sr)

    correlation = correlate(singer, reference, mode="full")
    lags = correlation_lags(len(singer), len(reference), mode="full")
    max_lag_frames = int(MAX_DELAY_SECONDS * ALIGNMENT_SR / ALIGNMENT_HOP_LENGTH)
    plausible = np.abs(lags) <= max_lag_frames
    best_lag = lags[plausible][np.argmax(correlation[plausible])]
    delay_seconds = best_lag * ALIGNMENT_HOP_LENGTH / ALIGNMENT_SR
    return delay_seconds

def midify(y: np.ndarray, sr: int | float) -> tuple[np.ndarray, np.ndarray]:
    """Extract confident voiced pitch estimates as fractional MIDI values.

    Args:
        y: Audio time series.
        sr: Sampling rate of ``y``.

    Returns:
        A tuple containing:
        - filtered_midi: Fractional MIDI-note values converted from pYIN F0 estimates.
        - filtered_times: Timestamps in seconds corresponding to each MIDI value.

    Frames without a finite F0 estimate, without a voiced classification, or with
    a voiced probability at or below ``VOICED_THRESHOLD`` are excluded.
    """
    f0, is_voiced, voiced_prob = librosa.pyin(
        y=y, sr=sr, fmin=BASE_MIN, fmax=BASE_MAX
    )
    valid = (np.isfinite(f0) & is_voiced & (voiced_prob > VOICED_THRESHOLD))

    times = librosa.times_like(f0, sr=sr)
    midi = librosa.hz_to_midi(f0)

    filtered_times = times[valid]
    filtered_midi = midi[valid]
    return filtered_midi, filtered_times

def score_melody(
        singer_y: np.ndarray,
        singer_sr: int | float,
        ref_y: np.ndarray,
        ref_sr: int | float,
        threshold: float = 0.05,
        adjustment_candidates: list[int] = [-12, 12]
    ) -> tuple[np.ndarray, np.ndarray, int]:
    """Compare a singer's aligned pYIN MIDI pitches against a reference melody.

    Args:
        singer_y: Singer audio time series.
        singer_sr: Sampling rate of ``singer_y``.
        ref_y: Reference audio time series.
        ref_sr: Sampling rate of ``ref_y``.
        threshold: Maximum allowed timestamp difference in seconds for pairing frames.
        adjustment_candidates: Candidate octave shifts in semitones to evaluate.

    Returns:
        A tuple of ``(results, matched_times, key_adj)``:
        - ``results``: Matched pitch differences in MIDI semitones after octave adjustment.
        - ``matched_times``: Singer timestamps (in seconds) shifted into the reference timeline.
        - ``key_adj``: Selected octave adjustment in semitones.
    """
    ref_midi, ref_times = midify(ref_y, ref_sr)
    singer_midi, singer_times = midify(singer_y, singer_sr)
    adj_singer_times = singer_times - get_offset(
        singer_y, singer_sr, ref_y, ref_sr
    )

    # Give one-to-one mapping for singer and reference
    right = np.searchsorted(ref_times, adj_singer_times)
    right = np.clip(right, 0, len(ref_times) - 1)
    left = np.clip(right - 1, 0, len(ref_times) - 1)
    indices = np.where(
        np.abs(ref_times[right] - adj_singer_times) <= np.abs(ref_times[left] - adj_singer_times),
        right, left
    )

    matched = np.abs(ref_times[indices] - adj_singer_times) < threshold
    results = ref_midi[indices][matched] - singer_midi[matched]

    # Return the octave-adjusted results
    key_adj = 0
    for candidate in adjustment_candidates:
        vf = np.vectorize(lambda x: x + candidate)
        adj_results = vf(results)
        if np.abs(np.median(adj_results)) <= np.abs(np.median(results)):
            results = adj_results
            key_adj = candidate

    return results, adj_singer_times[matched], key_adj

def score_tempo(
        singer_y: np.ndarray,
        singer_sr: int | float,
        ref_y: np.ndarray,
        ref_sr: int | float,
        match_threshold: float = 0.2
        ) -> tuple[list[tuple[float, float]], list, list]:
    """Detect and pair chronological singer and reference onset timestamps.

    Args:
        singer_y: Singer audio time series.
        singer_sr: Sampling rate of ``singer_y``.
        ref_y: Reference audio time series.
        ref_sr: Sampling rate of ``ref_y``.
        match_threshold: Maximum absolute time difference in seconds for a pair.

    Returns:
        A tuple of ``(matched, singer_extra, missed_ref)``:

        - ``matched``: A list of ``(singer_onset, ref_onset)`` pairs, in that
          order, whose timestamps are within ``match_threshold``.
        - ``singer_extra``: A list of singer onsets that did not fit within
          ``match_threshold`` of any reference onset; these are extra notes or
          events detected in the singer recording.
        - ``missed_ref``: A list of reference onsets that the singer did not
          match with their singing.
    """

    singer_onsets = librosa.onset.onset_detect(y=singer_y, sr=singer_sr, units='time')
    ref_onsets = librosa.onset.onset_detect(y=ref_y, sr=ref_sr, units='time')
    offset = get_offset(singer_y=singer_y, singer_sr=singer_sr, ref_y=ref_y, ref_sr=ref_sr)

    # Adjust singer_onsets by offset and remove negative times
    singer_onsets = singer_onsets - offset
    singer_onsets = singer_onsets[singer_onsets >= 0]

    matched = [] # pairs singer and ref onsets in that order
    singer_extra = [] # Extra onsets from singer
    missed_ref = [] # Extra onsets from reference (Singer missed them)
    s_index = 0
    r_index = 0
    while (s_index < len(singer_onsets)
           and r_index < len(ref_onsets)):
        s_onset = singer_onsets[s_index]
        r_onset = ref_onsets[r_index]

        if np.abs(s_onset - r_onset) <= match_threshold:
            matched.append((s_onset, r_onset))
            s_index += 1
            r_index += 1
        elif s_onset < r_onset:
            singer_extra.append(s_onset)
            s_index += 1
        else:
            missed_ref.append(r_onset)
            r_index += 1

    singer_extra.extend(singer_onsets[s_index:])
    missed_ref.extend(ref_onsets[r_index:])

    return matched, singer_extra, missed_ref

if __name__ == "__main__":
    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser(
        description="Extract and plot a vocal MIDI pitch contour with pYIN."
    )
    parser.add_argument(
        "file",
        help="Reference audio path, readable by librosa",
    )
    parser.add_argument(
        "comparison_file",
        nargs="?",
        help="Optional singer audio path; it is time-adjusted to the reference",
    )
    args = parser.parse_args()
    ref_y, ref_sr = librosa.load(args.file)

    midi, times = midify(ref_y, ref_sr)
    plt.figure(figsize=(16, 5))
    plt.scatter(times, midi, s=2, label="Reference")

    if args.comparison_file:
        comp_y, comp_sr = librosa.load(args.comparison_file)
        results, matched_times, key_adj = score_melody(
            comp_y, comp_sr, ref_y, ref_sr
        )
        print(np.median(results))
        print(f"Octave adjustment {key_adj}")

        comparison_midi, comparison_times = midify(comp_y, comp_sr)
        delay_seconds = get_offset(comp_y, comp_sr, ref_y, ref_sr)
        adjusted_comparison_times = comparison_times - delay_seconds

        plt.scatter(
            adjusted_comparison_times,
            list(map(lambda x: x - key_adj, comparison_midi)),
            s=2,
            label=f"Comparison (adjusted by {delay_seconds:+.3f} s)",
        )
        print(f"Estimated comparison-file delay: {delay_seconds:+.3f} seconds")

    plt.xlabel("Reference time (seconds)")
    plt.ylabel("Pitch (MIDI note)")
    plt.legend()
    plt.show()
