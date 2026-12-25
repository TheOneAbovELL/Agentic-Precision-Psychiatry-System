"""Task circuit scores for the MODMA dot-probe task (written now, applied when the files are available).

The dot-probe has three blocks - fear/neutral, sad/neutral, happy/neutral face pairs - with ~160 trials each. The fMRI paper
used a passive emotional-faces task and a Go/NoGo task, so these scores are PROXIES (protocol evidence level ``proxy``):

* activation circuits (NS sad, P happy): cue-locked source power change, log10 of mean squared amplitude 300-700 ms after
  cue onset over that of the -200..0 ms baseline, averaged over trials and over the circuit's regions;
* connectivity circuit (NT fear): cue-locked theta wPLI between the dorsal anterior cingulate and the insula, 0-500 ms;
* every block score is the block's value minus the mean of the other two blocks, so a block-independent response
  (the cue, the screen change) cancels and what is left is specific to that emotion.

Input trials are cortical region time courses ``(trials, regions, times)`` with the cue at ``t0_s`` seconds into the epoch.
"""

from __future__ import annotations

import numpy as np

from qeeg_pipeline.circuits.scores import ScoreError, node_pair_value

POWER_WINDOW_S = (0.3, 0.7)
BASELINE_S = (-0.2, 0.0)
CONNECTIVITY_WINDOW_S = (0.0, 0.5)
THETA_HZ = (4.0, 8.0)


def _slice(sfreq: float, t0_s: float, window: tuple[float, float], n_t: int) -> slice:
    a, b = int(round((t0_s + window[0]) * sfreq)), int(round((t0_s + window[1]) * sfreq))
    if a < 0 or b > n_t or b - a < 4:
        raise ScoreError(f"window {window} s does not fit an epoch of {n_t / sfreq:.2f} s with the cue at {t0_s} s")
    return slice(a, b)


def cue_power_change(
    trials: np.ndarray, sfreq: float, region_idx: list[int], *, t0_s: float = 0.2, window: tuple[float, float] = POWER_WINDOW_S
) -> float:
    """log10 power ratio (cue window over baseline), averaged over trials and the given regions."""
    if trials.ndim != 3 or trials.shape[0] < 10:
        raise ScoreError(f"need (trials >= 10, regions, times), got {trials.shape}")
    x = trials[:, region_idx, :].astype(np.float64)
    x = x - x[..., _slice(sfreq, t0_s, BASELINE_S, x.shape[-1])].mean(-1, keepdims=True)
    cue = (x[..., _slice(sfreq, t0_s, window, x.shape[-1])] ** 2).mean(-1)
    base = (x[..., _slice(sfreq, t0_s, BASELINE_S, x.shape[-1])] ** 2).mean(-1)
    ratio = np.log10(np.maximum(cue, 1e-30) / np.maximum(base, 1e-30))
    return float(ratio.mean())


def cue_wpli(
    trials: np.ndarray, sfreq: float, idx_a: list[int], idx_b: list[int], *, t0_s: float = 0.2, band: tuple[float, float] = THETA_HZ
) -> float:
    """wPLI between two nodes in the cue window, pooled over trials (one Hann-windowed segment per trial)."""
    if trials.shape[0] < 10:
        raise ScoreError(f"need at least 10 trials, got {trials.shape[0]}")
    sl = _slice(sfreq, t0_s, CONNECTIVITY_WINDOW_S, trials.shape[-1])
    x = trials[:, :, sl].astype(np.float64)
    x = (x - x.mean(-1, keepdims=True)) * np.hanning(x.shape[-1])
    spec = np.fft.rfft(x, axis=-1)
    freqs = np.fft.rfftfreq(x.shape[-1], 1.0 / sfreq)
    mask = (freqs >= band[0]) & (freqs <= band[1])
    if not mask.any():
        raise ScoreError("no frequency bin in the band for this window length")
    n_reg = trials.shape[1]
    mat = np.full((n_reg, n_reg), np.nan)
    for i in set(idx_a) | set(idx_b):
        for j in set(idx_a) | set(idx_b):
            if i < j:
                im = (spec[:, i, mask] * np.conj(spec[:, j, mask])).imag
                den = np.abs(im).sum()
                mat[i, j] = mat[j, i] = abs(im.sum()) / den if den > 0 else 0.0
    return node_pair_value(mat, idx_a, idx_b)


def block_contrast(block_values: dict[str, float], block: str) -> float:
    """The block's value minus the mean of the other blocks."""
    others = [v for k, v in block_values.items() if k != block and np.isfinite(v)]
    if block not in block_values or not np.isfinite(block_values[block]) or not others:
        return float("nan")
    return float(block_values[block] - np.mean(others))
