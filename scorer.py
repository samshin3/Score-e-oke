import librosa
import numpy as np
from scipy.signal import correlate, correlation_lags
import string
from difflib import SequenceMatcher

BASE_MIN = 65.4
BASE_MAX = 1046.5
VOICED_THRESHOLD = 0.35
ALIGNMENT_SR = 22_050
ALIGNMENT_HOP_LENGTH = 512
MAX_DELAY_SECONDS = 10

def _format_transcript(transcript: str) -> list[str]:
    """Normalize a text transcript into a list of lowercase ASCII word tokens.

    Replaces Cyrillic homoglyphs with ASCII equivalents, strips punctuation,
    normalizes whitespace/newlines to spaces, and lowercases the text.

    Args:
        transcript: Raw lyrics or speech transcript string.

    Returns:
        List of non-empty lowercase word tokens.
    """
    # reformat to ascii and remove punctuation
    homoglyphs = {
        'а': 'a', 'е': 'e', 'о': 'o', 'р': 'p', 'с': 'c', 
        'у': 'y', 'х': 'x', 'і': 'i', 'ј': 'j', 'ѕ': 's',
        'А': 'A', 'Е': 'E', 'О': 'O', 'Р': 'P', 'С': 'C',
        'Т': 'T', 'У': 'Y', 'Х': 'X'
    }
    homoglyph_table = str.maketrans(homoglyphs)
    extra_chars = "—–“”‘’…" 
    translator = str.maketrans('', '', string.punctuation + extra_chars)
    cleared_transcript = transcript.translate(translator)
    cleared_transcript = cleared_transcript.translate(homoglyph_table)

    # Standardize capitalization, whitespace and split into list, removing any empty strings
    transcript_list = cleared_transcript.replace('\n', ' ').lower().strip().split(' ')
    transcript_list = list(filter(lambda x: x != "", transcript_list))
    return transcript_list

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
    singer_aligned = (
        librosa.resample(singer_y, orig_sr=singer_sr, target_sr=ALIGNMENT_SR)
        if singer_sr != ALIGNMENT_SR
        else singer_y
    )
    ref_aligned = (
        librosa.resample(ref_y, orig_sr=ref_sr, target_sr=ALIGNMENT_SR)
        if ref_sr != ALIGNMENT_SR
        else ref_y
    )

    singer = _normalized_onset_envelope(singer_aligned, ALIGNMENT_SR)
    reference = _normalized_onset_envelope(ref_aligned, ALIGNMENT_SR)
    if len(singer) == 0 or len(reference) == 0:
        return 0.0

    correlation = correlate(singer, reference, mode="full")
    lags = correlation_lags(len(singer), len(reference), mode="full")
    max_lag_frames = int(MAX_DELAY_SECONDS * ALIGNMENT_SR / ALIGNMENT_HOP_LENGTH)
    plausible = np.abs(lags) <= max_lag_frames
    best_lag = lags[plausible][np.argmax(correlation[plausible])]
    delay_seconds = float(best_lag * ALIGNMENT_HOP_LENGTH / ALIGNMENT_SR)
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
        adjustment_candidates: tuple[int, ...] = (-12, 12)
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Compare a singer's aligned pYIN MIDI pitches against a reference melody.

    Args:
        singer_y: Singer audio time series.
        singer_sr: Sampling rate of ``singer_y``.
        ref_y: Reference audio time series.
        ref_sr: Sampling rate of ``ref_y``.
        threshold: Maximum allowed timestamp difference in seconds for pairing frames.
        adjustment_candidates: Candidate octave shifts in semitones to evaluate.

    Returns:
        A tuple of ``(individual_scores, results, matched_times, key_adj)``:
        - ``individual_scores``: 1D numpy array of normalized per-frame pitch
          scores in ``[0.0, 1.0]``, computed by clipping ``abs(results)`` to
          ``[0, 6]`` semitones and scaling via ``(6 - clipped_error) / 6``.
        - ``results``: 1D numpy array of signed matched pitch differences in MIDI
          semitones after octave adjustment.
        - ``matched_times``: 1D numpy array of singer timestamps (in seconds)
          shifted into the reference timeline for matched frames.
        - ``key_adj``: Selected octave adjustment in semitones.
    """
    MIN_MIDI = 0
    MAX_MIDI = 6
    ref_midi, ref_times = midify(ref_y, ref_sr)
    singer_midi, singer_times = midify(singer_y, singer_sr)
    if len(ref_times) == 0 or len(singer_times) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, 0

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
    base_results = ref_midi[indices][matched] - singer_midi[matched]
    if len(base_results) == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty, 0

    # Evaluate each octave shift candidate against the unshifted pitch deltas
    results = base_results
    best_median = float(np.abs(np.median(base_results)))
    key_adj = 0
    for candidate in adjustment_candidates:
        adj_results = base_results + candidate
        candidate_median = float(np.abs(np.median(adj_results)))
        if candidate_median < best_median:
            results = adj_results
            best_median = candidate_median
            key_adj = candidate

    clipped_errors = np.clip(np.abs(results), MIN_MIDI, MAX_MIDI)
    individual_scores = (MAX_MIDI - clipped_errors) / MAX_MIDI

    return individual_scores, results, adj_singer_times[matched], key_adj

def score_tempo(
        singer_y: np.ndarray,
        singer_sr: int | float,
        ref_y: np.ndarray,
        ref_sr: int | float,
        match_threshold: float = 0.2,
        tempo_thresholds: tuple[float, float] = (0.08, 0.15)
        ) -> tuple[list[int], np.ndarray, list[float], list[float]]:
    """Detect and pair chronological singer and reference onset timestamps.

    Estimates the global time lag between the singer and reference audio using
    onset envelope cross-correlation, aligns the singer onsets, and matches
    chronologically close onsets between the two tracks within a threshold.

    Args:
        singer_y: Singer audio time series.
        singer_sr: Sampling rate of ``singer_y``.
        ref_y: Reference audio time series.
        ref_sr: Sampling rate of ``ref_y``.
        match_threshold: Maximum absolute time difference in seconds to consider
            a singer onset and reference onset as paired. Defaults to 0.2.
        tempo_thresholds: Tuple of ``(perfect_threshold, good_threshold)`` in
            seconds used to bucket absolute matched onset deltas into
            ``[perfect, good, bad]`` counts. Defaults to ``(0.08, 0.15)``.

    Returns:
        A tuple of ``(results, matched_results, singer_extra, missed_ref)``:
        - ``results``: List of 3 integers ``[perfect, good, bad]`` counting
          matched onsets with ``abs(delta) < tempo_thresholds[0]`` (perfect),
          ``< tempo_thresholds[1]`` (good), and ``>= tempo_thresholds[1]`` (bad).
        - ``matched_results``: 1D numpy array of time deltas (in seconds)
          calculated as ``(singer_onset - ref_onset)`` for each matched pair.
        - ``singer_extra``: List of singer onset timestamps (in seconds) that
          could not be paired with any reference onset (extra sung notes).
        - ``missed_ref``: List of reference onset timestamps (in seconds) that
          the singer missed or did not attack in time.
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
    matched_results = np.array(list(map(lambda x: x[0] - x[1], matched)))

    results = [0, 0, 0]
    for result in abs(matched_results):
        if result < tempo_thresholds[0]:
            results[0] += 1
        elif result < tempo_thresholds[1]:
            results[1] += 1
        else:
            results[2] += 1

    return results, matched_results, singer_extra, missed_ref

def score_lyrics(actual_lyrics: str, singer_transcript: str) -> np.float64:
    """Evaluate lyrical accuracy between ground-truth lyrics and a singer's transcript.

    Both inputs are normalized by converting unicode homoglyphs, removing
    punctuation, standardizing whitespace, and converting to lowercase word tokens.
    SequenceMatcher opcodes are evaluated:
    - ``insert``: Ignored (handles ad-libs, scatting, and vocal percussion).
    - ``equal`` / ``delete``: Whole-block sequence similarity ratios are added.
    - ``replace``: Character-level SequenceMatcher ratios are evaluated pairwise
      across matched word positions to award partial credit for mispronunciations
      or phonetic approximations.

    Args:
        actual_lyrics: Ground truth lyrics as a raw string.
        singer_transcript: Transcribed speech/lyrics from the singer's performance.

    Returns:
        np.float64: Mean similarity score ranging from 0.0 (completely inaccurate)
        to 1.0 (perfect match).
    """

    # standardize lyrics and transcript
    lyrics_sec = _format_transcript(actual_lyrics)
    transcript_sec = _format_transcript(singer_transcript)

    seq = SequenceMatcher(None, lyrics_sec, transcript_sec, autojunk=False)
    ratios = []

    for op, i1, i2, j1, j2 in seq.get_opcodes():
        if op == "insert":
            continue
        line1 = lyrics_sec[i1:i2]
        line2 = transcript_sec[j1:j2]
        subseq = SequenceMatcher(None, line1, line2, autojunk=False)

        # Sang the correct lyrics or missed a few words.
        if op == "equal" or op == "delete":
            ratios.append(subseq.ratio())
        # Get ratio for each word in the list
        elif op == "replace":
            for i in range(min(len(line1), len(line2))):
                subsubseq = SequenceMatcher(None, line1[i], line2[i], autojunk=False)
                ratios.append(subsubseq.ratio())

    if not ratios:
        return np.float64(0.0)

    return np.float64(np.mean(ratios))

if __name__ == "__main__":
    import json
    import time
    REF_PATH = "separated/htdemucs/Sample Song/vocals.wav"
    SINGER_PATH = "separated/htdemucs/Sample singalong/vocals.wav"

    start_time = time.time()
    singer_y, singer_sr = librosa.load(SINGER_PATH)
    ref_y, ref_sr = librosa.load(REF_PATH)

    with open("lrclib-sample.json", 'r') as file:
        lyrics = json.load(file)
    with open("test.json", 'r') as file:
        singer_transcript = json.load(file)

    melody_score, results, matched_times, key = score_melody(singer_y, singer_sr, ref_y, ref_sr)
    tempo_counts, matched_results, singer_extra, missed_ref = score_tempo(singer_y, singer_sr, ref_y, ref_sr)
    lyrics_score = score_lyrics(lyrics["plainLyrics"], singer_transcript["text"])

    print(f"raw tempo: {tempo_counts}")
    tempo_score = (
        (tempo_counts[0] + tempo_counts[1] * 0.6) / len(matched_results)
        if len(matched_results) > 0
        else 0.0
    )
    melody_mean = float(melody_score.mean()) if len(melody_score) > 0 else 0.0

    # hard coded weighted average
    weighted_avg = (lyrics_score * 0.2) + (melody_mean * 0.4) + (tempo_score * 0.4)
    final_score = round(weighted_avg * 100, 2)
    print(f"lyrics: {lyrics_score}")
    print(f"melody: {melody_mean}")
    print(f"tempo: {tempo_score}")
    print(f"weighted score: {final_score}")
    print(f"run time: {time.time() - start_time}")