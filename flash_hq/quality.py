# SPDX-License-Identifier: Apache-2.0
"""Matched-loudness Audiobox inference and listening exports. Never used for training."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d
import soundfile as sf

from ._runtime import audio_output


def loudness(x):
    if not np.any(x):
        raise ValueError("No audio energy")
    return float(audio_output.TARGET_LUFS - 20 * math.log10(audio_output.track_gain(x)))


def normalize(x, target=-16.):
    for _ in range(6):
        x = x * np.float32(10 ** ((target - loudness(x)) / 20))
        if abs(loudness(x) - target) < .001:
            return x
    raise ValueError("Unable to reach target loudness")


def master(x, target=-19.):
    y = normalize(x, target)
    passes = 0
    while np.max(np.abs(y)) >= .999 and passes < 5:
        gain = np.minimum(1., .985 / maximum_filter1d(np.abs(y).max(1), size=1441).clip(1.e-12))
        y = normalize(y * gaussian_filter1d(gain, 96)[:, None], target)
        passes += 1
    if np.max(np.abs(y)) >= .999:
        raise ValueError("Cannot render without clipping")
    return y, passes


def write_listening(path, x):
    """Write and reopen a level-matched, 48 kHz stereo PCM24 WAV."""
    y, passes = master(x)
    sf.write(path, y, 48000, subtype="PCM_24")
    z, rate = sf.read(path, dtype="float32")
    lufs = loudness(z)
    if rate != 48000 or z.shape != (len(x), 2) or sf.info(path).subtype != "PCM_24" or abs(lufs + 19) > .003:
        raise RuntimeError("Invalid listening export")
    return dict(rate=rate, frames=len(z), subtype="PCM_24", channels=2, lufs=lufs,
                peak=float(np.max(np.abs(z))), linked_peak_passes=passes)


def load_predictor(directory):
    """Use the installed predictor's inference as released, with local safetensors only."""
    import torch
    from audiobox_aesthetics.infer import AesPredictor, AesMultiOutput, Normalize, AXES_NAME
    from safetensors.torch import load_file

    folder = Path(directory)
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

    class LocalPredictor(AesPredictor):
        def setup_model(self):
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model = AesMultiOutput(**config)
            model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
            self.model = model.eval().requires_grad_(False).to(self.device)
            self.target_transform = {
                axis: Normalize(mean=model.target_transform[axis]["mean"], std=model.target_transform[axis]["std"])
                for axis in AXES_NAME
            }

    return LocalPredictor(checkpoint_pth=None, precision="32")


def score_array(predictor, audio, *, trajectory=False):
    """Call the original predictor once. Optionally retain its pre-pooling 10 s PQ values."""
    import torch

    tensor = torch.from_numpy(np.ascontiguousarray(audio.T, dtype="float32"))
    chunks = []

    def capture(_, inputs, outputs):
        chunks.extend(predictor.target_transform["PQ"].inverse(outputs["PQ"]).detach().flatten().cpu().tolist())

    handle = predictor.model.register_forward_hook(capture) if trajectory else None
    try:
        rows = predictor.forward([{"path": tensor, "sample_rate": 48000}])
    finally:
        if handle:
            handle.remove()
    if len(rows) != 1 or set(rows[0]) != {"PQ", "PC", "CE", "CU"}:
        raise RuntimeError("Unexpected output from Audiobox")
    result = {k: float(v) for k, v in rows[0].items()}
    if not all(math.isfinite(v) for v in result.values()):
        raise RuntimeError("Nonfinite quality score")
    if trajectory:
        weights = [min(480000, len(audio) - a) for a in range(0, len(audio), 480000)]
        if len(chunks) != len(weights) or abs(np.average(chunks, weights=weights) - result["PQ"]) > 1.e-5:
            raise RuntimeError("Window scores do not reproduce duration-weighted PQ")
        result["pq_windows"] = chunks
    return result
