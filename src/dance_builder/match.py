import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 8000  # Hz — sufficient for fingerprinting, keeps arrays small

_COARSE_HOP = 512   # 64ms per frame — rough alignment
_FINE_HOP = 64      # 8ms per frame — precise alignment
_FINE_WINDOW_SEC = 5.0  # fine stage stays within ±5s of coarse — prevents locking onto wrong beat
_N_SPEC_BINS = 32   # frequency groups for coarse spectrogram matching


@dataclass
class ClipMatch:
    path: Path
    offset: float     # seconds into master where the clip's content starts
    duration: float   # seconds of clip content used
    confidence: float
    clip_trim: float  # seconds to skip from the start of the clip (pre-music material)


def _load_audio(path: Path) -> np.ndarray:
    """Extract audio via ffmpeg as raw 32-bit float PCM — works with any format."""
    result = subprocess.run(
        [
            "ffmpeg", "-v", "error",
            "-i", str(path),
            "-map", "0:a:0",  # first audio stream only — avoids undecodable secondary streams
            "-f", "f32le", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32)


def _rms_envelope(y: np.ndarray, hop: int) -> np.ndarray:
    n_frames = len(y) // hop
    frames = y[: n_frames * hop].reshape(n_frames, hop)
    return np.sqrt(np.mean(frames**2, axis=1))


def _spectrogram_features(y: np.ndarray) -> np.ndarray:
    """Log-power spectrogram grouped into N_SPEC_BINS frequency bands.
    Uses a Hanning-windowed STFT with a 4x larger FFT than the hop size,
    giving 4x better frequency resolution (3.9 Hz vs 15.6 Hz per bin at 8kHz).
    Finer frequency resolution makes spectral features more distinctive for
    matching — especially for identifying specific chords and melodies."""
    fft_size = _COARSE_HOP * 4  # 2048 samples = 256ms at 8kHz
    window = np.hanning(fft_size)
    n_frames = max(1, (len(y) - fft_size) // _COARSE_HOP + 1)
    frames = np.stack([y[j * _COARSE_HOP : j * _COARSE_HOP + fft_size] * window
                       for j in range(n_frames)])
    spec = np.log1p(np.abs(np.fft.rfft(frames, axis=1)) ** 2)  # (n_frames, fft_size//2+1)
    # Skip DC bin; group remaining bins evenly
    n_freqs = spec.shape[1] - 1
    step = max(1, n_freqs // _N_SPEC_BINS)
    return np.stack(
        [spec[:, 1 + i * step : 1 + (i + 1) * step].mean(axis=1) for i in range(_N_SPEC_BINS)],
        axis=1,
    )  # (n_frames, N_SPEC_BINS)


def _onset_strength(y: np.ndarray) -> np.ndarray:
    """Upward RMS changes at fine resolution — captures when beats hit."""
    rms = _rms_envelope(y, _FINE_HOP)
    diff = np.diff(rms, prepend=rms[0])
    return np.maximum(diff, 0)


def _normed(x: np.ndarray) -> np.ndarray:
    return x / (np.std(x) + 1e-10)


def _xcorr(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int]:
    n_fft = 2 ** int(np.ceil(np.log2(len(a) + len(b))))
    corr = np.fft.irfft(np.fft.rfft(a, n_fft) * np.conj(np.fft.rfft(b, n_fft)))
    return corr, n_fft


def _best_lag(corr: np.ndarray, n_fft: int, lo: int, hi: int) -> tuple[int, float]:
    """Find the best lag in [lo, hi] (inclusive, can be negative).
    Negative lags live at the tail of the FFT output (circular wrap-around):
    lag -k is stored at corr[n_fft - k]."""
    best_lag, best_val = lo, -np.inf

    pos_lo, pos_hi = max(0, lo), min(hi, n_fft // 2)
    if pos_lo <= pos_hi:
        rel = int(np.argmax(corr[pos_lo : pos_hi + 1]))
        val = float(corr[pos_lo + rel])
        if val > best_val:
            best_val, best_lag = val, pos_lo + rel

    neg_lo, neg_hi = max(lo, -(n_fft // 2)), min(hi, -1)
    if neg_lo <= neg_hi:
        ci_lo, ci_hi = n_fft + neg_lo, n_fft + neg_hi
        rel = int(np.argmax(corr[ci_lo : ci_hi + 1]))
        val = float(corr[ci_lo + rel])
        if val > best_val:
            best_val, best_lag = val, neg_lo + rel

    return best_lag, best_val


def _find_offset(
    master: np.ndarray, clip: np.ndarray, label: str = "", debug: bool = False
) -> tuple[float, float, float]:
    """Two-stage sync: multi-band RMS envelope for rough placement, then onset
    strength within ±30s for precise beat-level alignment.
    Returns (master_offset, clip_trim, confidence)."""

    # Stage 1: coarse via spectrogram cross-correlation.
    # Cross-correlate each of N_SPEC_BINS frequency bands independently and sum.
    # Independent bands agreeing at the same lag produce a sharp, reliable peak
    # even when the overall loudness profile is nearly flat throughout the song.
    m_spec = _spectrogram_features(master)   # (m_frames, N_SPEC_BINS)
    c_spec = _spectrogram_features(clip)     # (c_frames, N_SPEC_BINS)

    total_corr: np.ndarray | None = None
    c_n = 0
    for b in range(_N_SPEC_BINS):
        corr, n = _xcorr(_normed(m_spec[:, b]), _normed(c_spec[:, b]))
        if total_corr is None:
            total_corr, c_n = np.zeros(n), n
        total_corr += corr[:n]

    coarse_lag, _ = _best_lag(
        total_corr, c_n,
        lo=-(len(c_spec) - 1),
        hi=len(m_spec) - 1,
    )
    coarse_sec = coarse_lag * _COARSE_HOP / SAMPLE_RATE

    if debug:
        print(f"  [{label}] coarse estimate: {coarse_sec:+.2f}s")

    # Stage 2: fine via onset strength with Gaussian weighting around the coarse estimate.
    # Dance music has a periodic beat structure so the raw onset correlation peaks at
    # every beat position. A hard window still lets the wrong beat win if it happens to
    # correlate slightly better. Gaussian weighting continuously penalises deviation from
    # the coarse estimate, so the correct beat wins even when a nearby wrong beat has a
    # marginally higher raw correlation.
    f_master = _normed(_onset_strength(master))
    f_clip = _normed(_onset_strength(clip))
    f_corr, f_n = _xcorr(f_master, f_clip)

    coarse_fine = int(coarse_sec * SAMPLE_RATE / _FINE_HOP)
    window = int(_FINE_WINDOW_SEC * SAMPLE_RATE / _FINE_HOP)
    sigma = int(1.5 * SAMPLE_RATE / _FINE_HOP)  # 1.5 s — half-width of Gaussian penalty

    # Place the Gaussian at the coarse position in the (possibly wrapped) FFT output
    center = coarse_fine if coarse_fine >= 0 else f_n + coarse_fine
    gauss = np.exp(-0.5 * ((np.arange(len(f_corr)) - center) / sigma) ** 2)
    fine_lag, fine_val = _best_lag(
        f_corr * gauss, f_n,
        lo=coarse_fine - window,
        hi=coarse_fine + window,
    )
    fine_sec = fine_lag * _FINE_HOP / SAMPLE_RATE
    # Report unweighted confidence so the threshold stays meaningful
    raw_idx = fine_lag if fine_lag >= 0 else f_n + fine_lag
    confidence = float(f_corr[raw_idx]) / (len(f_clip) + 1e-10)

    if debug:
        print(f"  [{label}] fine estimate:   {fine_sec:+.2f}s  (confidence {confidence:.3f})")

    # Negative lag means the clip started before the master — trim the clip instead
    if fine_sec >= 0:
        return fine_sec, 0.0, confidence
    else:
        return 0.0, -fine_sec, confidence


def _video_duration(path: Path) -> float:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def match_clips(
    audio_path: Path, video_paths: list[Path], debug: bool = False
) -> list[ClipMatch]:
    """Detect where each video clip falls on the master audio timeline."""
    master = _load_audio(audio_path)
    master_duration = len(master) / SAMPLE_RATE

    matches = []
    for path in video_paths:
        clip = _load_audio(path)
        offset, clip_trim, confidence = _find_offset(master, clip, label=path.name, debug=debug)
        video_dur = _video_duration(path)
        duration = min(video_dur - clip_trim, master_duration - offset)
        matches.append(ClipMatch(
            path=path, offset=offset, duration=duration,
            confidence=confidence, clip_trim=clip_trim,
        ))

    matches.sort(key=lambda m: m.offset)

    return [m for m in matches if m.duration > 0.1]
