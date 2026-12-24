# SPDX-License-Identifier: Apache-2.0
"""Reference arm for process-isolated comparisons. No HQ solver or OLA on this path."""
import os

import numpy as np
import torch

from ._runtime.timeline import Timeline


def child_environment(parent=None):
    """Return a new, neutral child environment without changing the calling process."""
    copied = dict(os.environ if parent is None else parent)
    for name in list(copied):
        if name.upper() in ("ACEMUSIC_DECODER_HALF", "ACEMUSIC_ENGINE_LORA"):
            del copied[name]
    copied["ACEMUSIC_COMPILE"] = "0"
    return copied


@torch.inference_mode()
def stream_latents(dit, tokens, condition, seed, *, tick=None):
    time = Timeline(redo=16, fixed_window=True)
    outputs = []
    while (window := time.next_window(len(tokens), closed=True)) is not None:
        if tick:
            tick()
        codes, reference = tokens[window.start:window.end], time.reference(window)
        z, _ = dit.generate(codes, condition, reference, seed=seed, redo=window.redo, steps=16,
                            scale=1., sampler="midpoint", full_context=False, noise=None)
        z = z.float().cpu().numpy()
        if not np.array_equal(z[:window.locked], reference[:window.locked]):
            raise RuntimeError("Invalid streaming reference")
        time.latent = np.concatenate((time.latent[:window.start], z))
        outputs.append(z)
    return outputs


@torch.inference_mode()
def stream_decode(decoder, latents, frames, *, tick=None):
    if (decoder.chunk, decoder.overlap, decoder.half) != (128, 32, True):
        raise RuntimeError("Baseline must use hard16 128/32")
    time = Timeline(redo=16, fixed_window=True)
    parts = []
    for z in latents:
        if tick:
            tick()
        w = time.next_window(frames, closed=True)
        if w is None or len(z) != w.end - w.start:
            raise RuntimeError("Baseline window mismatch")
        raw = decoder.decode(z).cpu().numpy()
        start, audio = time.accept(w, z, raw, codec_tail=0)
        if start != sum(map(len, parts)) or start != w.start * 1920:
            raise RuntimeError("Baseline timeline mismatch")
        parts.append(audio)
    if time.next_window(frames, closed=True) is not None:
        raise RuntimeError("Missing baseline window")
    _, tail = time.finish()
    pcm = np.concatenate([*parts, tail])
    if pcm.shape != (frames * 1920, 2) or not np.isfinite(pcm).all():
        raise RuntimeError("Baseline PCM mismatch")
    return pcm
