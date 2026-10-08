import librosa
import numpy as np
from scipy.signal import correlate, correlation_lags

BASE_MIN = 65.4
BASE_MAX = 1046.5
VOICED_THRESHOLD = 0.35
ALIGNMENT_SR = 22_050
ALIGNMENT_HOP_LENGTH = 512
MAX_DELAY_SECONDS = 10

def _normalized_onset_envelope(path: str) -> np.ndarray:
    audio, sr = librosa.load(path, sr=ALIGNMENT_SR, mono=True)
    envelope = librosa.onset.onset_strength(
        y=audio, sr=sr, hop_length=ALIGNMENT_HOP_LENGTH
    )
    return (envelope - np.mean(envelope)) / (np.std(envelope) + 1e-8)

def get_offset(singer_path: str, ref_path: str) -> float:
    singer = _normalized_onset_envelope(singer_path)
    reference = _normalized_onset_envelope(ref_path)

    correlation = correlate(singer, reference, mode="full")
    lags = correlation_lags(len(singer), len(reference), mode="full")
    max_lag_frames = int(MAX_DELAY_SECONDS * ALIGNMENT_SR / ALIGNMENT_HOP_LENGTH)
    plausible = np.abs(lags) <= max_lag_frames
    best_lag = lags[plausible][np.argmax(correlation[plausible])]
    delay_seconds = best_lag * ALIGNMENT_HOP_LENGTH / ALIGNMENT_SR
    return delay_seconds

def midify(file: str) -> tuple[np.ndarray, np.ndarray]:
    """Extract confident voiced pitch estimates as fractional MIDI values.

    Args:
        file: Path to an audio file readable by librosa.

    Returns:
        A tuple containing:
        - filtered_midi: Fractional MIDI-note values converted from pYIN F0 estimates.
        - filtered_times: Timestamps in seconds corresponding to each MIDI value.

    Frames without a finite F0 estimate, without a voiced classification, or with
    a voiced probability at or below ``VOICED_THRESHOLD`` are excluded.
    """
    y, sr = librosa.load(file)
    f0, is_voiced, voiced_prob = librosa.pyin(y=y, fmin = BASE_MIN, fmax = BASE_MAX)
    valid = (np.isfinite(f0) & is_voiced & (voiced_prob > VOICED_THRESHOLD))

    times = librosa.times_like(f0, sr=sr)
    midi = librosa.hz_to_midi(f0)

    filtered_times = times[valid]
    filtered_midi = midi[valid]
    return filtered_midi, filtered_times

def score_melody(
        singer_path: str, 
        ref_path: str, 
        threshold: float = 0.05,
        adjustment_candidates: list[int] = [-12, 12]
    ) -> tuple[np.ndarray, np.ndarray, int]:
    
    ref_midi, ref_times = midify(ref_path)
    singer_midi, singer_times = midify(singer_path)
    adj_singer_times = singer_times - get_offset(singer_path, ref_path)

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
    results, times, key_adj = score_melody(args.comparison_file, args.file)
    print(np.median(results))
    print(f"Octave adjustment {key_adj}")

    midi, times = midify(args.file)
    plt.figure(figsize=(16, 5))
    plt.scatter(times, midi, s=2, label="Reference")

    if args.comparison_file:
        comparison_midi, comparison_times = midify(args.comparison_file)
        delay_seconds = get_offset(args.comparison_file, args.file)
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
