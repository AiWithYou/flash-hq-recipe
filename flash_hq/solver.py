# SPDX-License-Identifier: Apache-2.0
"""Frozen E7_window_auto_1p50_100. Full-context 16-step midpoint with shared DiT stem."""
from __future__ import annotations

from pathlib import Path
import math

import torch
from torch.nn import functional as F

from ._runtime.backend.pytorch.dit_noise import seeded_noise
from ._runtime.backend.pytorch.dit_sampling import euler_times


def full_noise(frames: int, seed: int, noise_mode: str = "released"):
    if frames <= 0:
        raise ValueError("Positive frame count required")
    if noise_mode == "released":
        return seeded_noise(frames, seed)
    if noise_mode != "window_owner" or frames != 880:
        raise ValueError("window_owner is restricted to the 880-frame regression fixture")
    noise = seeded_noise(768, seed)
    return torch.cat([noise[:752], noise[240:368]])


def _guide(pos, neg, previous, valid, settings):
    delta = (pos - neg + settings["apg_momentum"] * previous) * valid
    value = delta.float()
    direction = pos.float() * valid
    norm = value.square().sum(0).sqrt().to(delta.dtype)
    factor = (settings["apg_norm_threshold"] / norm.clamp_min(1e-12)).clamp_max(1.)
    value = (delta * factor).float()
    unit = direction / direction.square().sum(0).sqrt().clamp_min(1e-12)
    parallel = (value * unit).sum(0) * unit
    orthogonal = (value - parallel).to(pos.dtype)
    guided = pos + 1.5 * (orthogonal + settings["apg_eta"] * parallel.to(pos.dtype))
    return guided.float() * valid, delta


def _stem(net, state, time, prepared):
    from ._runtime.backend.pytorch.dit_tower import _refiner_mixer

    prefix, static, music, positions, reverse = prepared
    target = net.target_proj(state.to(net.proj_in.weight.dtype))
    audio = F.linear(torch.cat((target, static), -1), net.proj_in.weight[:, :, 0], net.proj_in.bias) + music
    h = torch.cat((prefix, net.t_embed(time).unsqueeze(1), audio.unsqueeze(0)), 1)
    for index in range(18):
        layer = net.transformer.layers[index]
        if hasattr(layer, "self_attn"):
            h = layer(h, position_embeddings=positions, attention_mask=None)
        elif index % 2:
            h = layer(h[:, reverse], position_embeddings=positions)[:, reverse]
        else:
            h = layer(h, position_embeddings=positions)
    # Both paths see this exact input. They first diverge at layer 18's audio read.
    first_mixer = _refiner_mixer(net.transformer.layers[18], h, positions, None, None)
    return h, positions, reverse, len(state), first_mixer


def _tail(net, entry, enabled):
    from ._runtime.backend.pytorch.dit_tower import _refiner_layer

    h, positions, reverse, n, first_mixer = entry
    tr = net.transformer
    for i in range(18, 24):
        layer = tr.layers[i]
        rev = reverse if i % 2 and hasattr(layer, "linear_attn") else None
        h = _refiner_layer(layer, h, positions, None, rev, h.shape[1] - n, tr.attention,
                           enabled=enabled, mixer=first_mixer if i == 18 else None)
    out = tr.norm(h)[0, -n:]
    return net.flow_head(F.linear(out, net.proj_out.weight[:, :, 0].T, net.proj_out.bias))


def load_dit(model_dir, device="cuda"):
    from ._runtime.backend.pytorch.dit import AceMusicFlashDiT

    dit = AceMusicFlashDiT(Path(model_dir) / "dit", device)
    required = {"apg_momentum": -.75, "apg_eta": 0., "apg_norm_threshold": 2.5, "shift": 1.}
    if any(dit.settings.get(k) != v for k, v in required.items()):
        raise ValueError("Checkpoint does not match the fixed APG recipe")
    layers = dit.model.transformer.layers
    if len(layers) != 24 or not all(hasattr(layers[i], "refiner_scale") for i in range(18, 24)):
        raise ValueError("Expected 18 stem and 6 refiner layers")
    if any(p.requires_grad for p in dit.model.parameters()):
        raise RuntimeError("Expected an inference-only DiT")
    return dit


@torch.inference_mode()
def solve(dit, music_tokens, condition, seed, *, noise_mode="released", tick=None):
    """Generate a float32 [frames, 128] tensor. No weights or buffers are toggled."""
    ids = list(music_tokens)
    n = len(ids)
    eps = full_noise(n, seed, noise_mode).to(dit.device)
    pad = n + n % 2
    codes = torch.as_tensor(ids + ids[-1:] * (pad - n), device=dit.device)
    mask = torch.arange(pad, device=dit.device) < n
    (prompt, lyric), _ = dit._conditions(condition)
    source = dit.silence.repeat(math.ceil(pad / len(dit.silence)), 1)[:pad]
    cond = dit.model.prepare_window(source, mask.long(), codes, prompt, lyric)
    valid = mask[:, None]
    previous = torch.zeros_like(source, dtype=torch.bfloat16)
    calls = 0

    def velocity(x, t, primary):
        nonlocal previous, calls
        if tick:
            tick()
        state = torch.where(valid, x, source)
        tm = torch.tensor([t], device=dit.device, dtype=torch.float32)
        shared = _stem(dit.model, state, tm, cond)
        positive, negative = _tail(dit.model, shared, True), _tail(dit.model, shared, False)
        calls += 2
        out, momentum = _guide(positive, negative, previous, valid, dit.settings)
        if primary:
            previous = momentum
        return out * valid

    # Reconstruct the same state pair at every node, including at t=1.
    grid = euler_times(16, 1.).tolist()
    ep = torch.cat((eps, source[n:]))
    x0 = torch.zeros_like(ep)
    for t, end in zip(grid, grid[1:]):
        x = (1 - t) * x0 + t * ep
        k = velocity(x, t, True).float()
        tm = (t + end) / 2
        half = (1 - tm) * (x - t * k) + tm * (x + (1 - t) * k)
        mid = velocity(half, tm, False).float()
        x0, ep = x - t * mid, x + (1 - t) * mid
    z = x0[:n].float().contiguous()
    if calls != 64 or z.shape != (n, 128) or not torch.isfinite(z).all():
        raise RuntimeError("Invalid M1 trajectory")
    return z, dict(nfe=calls, auto=1.5, seed=seed, frames=n, noise_mode=noise_mode, steps=16,
                   shared_layers=18, refiner_layers=6)
