# SPDX-License-Identifier: Apache-2.0
"""Non-ranking acoustic diagnostics at 48 kHz, including active-region dynamics."""
from __future__ import annotations

import math
import numpy as np
from scipy import fft, signal

from ._runtime.audio_output import K_WEIGHT
from .quality import normalize

RATE = 48000
HOP = RATE // 10


def db(x):
    return 10 * np.log10(np.maximum(x, 1.e-24))


def loudness_range(filtered):
    """K-weighted three-second blocks, 1 s hop, gated 10th to 95th percentiles."""
    power = (filtered[:len(filtered) // RATE * RATE] ** 2).sum(1).reshape(-1, RATE).mean(1)
    if len(power) < 3:
        return 0.
    blocks = np.convolve(power, np.ones(3) / 3, mode="valid")
    blocks = blocks[db(blocks) - .691 > -70]
    if not len(blocks):
        return 0.
    a, b = np.percentile(db(blocks[blocks >= blocks.mean() * .01]) - .691, [10, 95])
    return float(b - a)


def dynamics(x):
    """PLR uses a 4x oversampled peak. Crest uses a sample peak and per-channel RMS.

    Active hops are the union of 400 ms stereo blocks (100 ms stride) passing the
    BS.1770 absolute -70 LUFS and relative -10 LU gates. No cuts before filtering.
    """
    if x.ndim != 2 or x.shape[1] != 2 or len(x) < 4 * HOP or not np.isfinite(x).all():
        raise ValueError("Need at least 400 ms of finite stereo PCM")
    weighted = signal.sosfilt(K_WEIGHT, x, axis=0)
    lra = loudness_range(weighted)
    length = len(x) // HOP * HOP
    energy = np.square(weighted[:length]).sum(axis=1).reshape(-1, HOP).mean(axis=1)
    blocks = np.convolve(energy, np.full(4, .25), mode="valid")
    audible = blocks > 10 ** ((-70 + .691) / 10)
    if not audible.any():
        raise ValueError("No active blocks")
    keep = audible & (blocks >= blocks[audible].mean() * .1)
    active = np.convolve(keep.astype("int8"), np.ones(4, dtype="int8")) > 0
    active_lufs = -.691 + db(blocks[keep].mean())
    sound = x[:length].reshape(-1, HOP, 2)[active]
    peak = float(np.max(np.abs(sound)))
    rms = math.sqrt(float(np.mean(np.square(sound), dtype=np.float64)))
    # Compute oversampled peaks before masking so the gate cannot introduce edge transients.
    true_peak = peak
    for start in range(0, len(active), 40):
        stop = min(start + 40, len(active))
        left, right = max(start * HOP - 64, 0), min(stop * HOP + 64, len(x))
        up = signal.resample_poly(x[left:right], 4, 1, axis=0)
        included = up[(start * HOP - left) * 4:(stop * HOP - left) * 4].reshape(-1, HOP * 4, 2)
        if active[start:stop].any():
            true_peak = max(true_peak, float(np.max(np.abs(included[active[start:stop]]))))
    return dict(LRA=lra, PLR=float(20 * math.log10(true_peak) - active_lufs),
                crest_active=20 * math.log10(peak / rms), active_lufs=float(active_lufs),
                active_dbtp=20 * math.log10(true_peak), active_fraction=float(active.mean()),
                active_blocks=int(keep.sum()), total_blocks=len(blocks))


def high_line25(x):
    """25 Hz envelope line in the 3–12 kHz band relative to flanking Welch bins."""
    filt = signal.butter(4, [3000, 12000], btype="bandpass", fs=RATE, output="sos")
    y = signal.sosfilt(filt, x[:len(x) // 96 * 96], axis=0)
    mag = np.sqrt(np.mean(y.reshape(-1, 96, 2) ** 2, axis=(1, 2)))
    log_mag = 20 * np.log10(np.maximum(mag, max(1.e-16, mag.max() * 1.e-3)))
    mod = signal.butter(4, [20, 80], btype="bandpass", fs=500, output="sos")
    motion = signal.sosfiltfilt(mod, log_mag)[40:-40]
    if len(motion) < 1000:
        raise ValueError("25 Hz guard requires at least 2.16 seconds")
    f, p = signal.welch(motion, 500, nperseg=1000, noverlap=500, window="hann")
    dist = abs(f - 25.)
    return float(db(p[dist == 0][0]) - db(p[(dist >= 1.5) & (dist <= 4)].mean()))


def flatness(x):
    win = signal.windows.hann(2048, sym=False).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x.T, 2048, axis=1)[:, ::480, :]
    pooled = np.empty((len(frames[0]), 1025), np.float32)
    for i in range(0, len(pooled), 512):
        transformed = fft.rfft(frames[:, i:i + 512] * win, axis=-1)
        pooled[i:i + 512] = np.sqrt(np.mean(np.abs(transformed) ** 2, axis=0))
    p = pooled.T ** 2
    reg = p[128:512, p.sum(0) > p.sum(0).max() * 1e-5]
    y = reg + max(1e-20, p.mean() * 1e-10)
    return float((np.exp(np.log(y).mean(0)) / y.mean(0)).mean())


def correlation(x):
    """8–20 kHz interchannel correlation, as in the fixed regression baseline."""
    y = x - x.mean(axis=0, dtype=np.float64).astype(x.dtype)
    spec = fft.rfft(y.T, axis=-1)
    a, b = spec[:, math.ceil(8000 * len(x) / RATE):math.ceil(20000 * len(x) / RATE)]
    aa = np.sum(np.abs(a) ** 2, dtype=np.float64)
    bb = np.sum(np.abs(b) ** 2, dtype=np.float64)
    ab = np.sum((a * b.conj()).real, dtype=np.float64)
    return float(np.clip(ab / max(1.e-24, math.sqrt(aa * bb)), -1, 1))


def measure(x):
    normalized = normalize(x)
    return dict(**dynamics(normalized), high_line25=high_line25(x), corr=correlation(normalized),
                flat=flatness(normalized))
