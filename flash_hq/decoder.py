# SPDX-License-Identifier: Apache-2.0
"""Complex OLA over FP16 decoder predictions, followed by one centered FP32 iSTFT."""
from pathlib import Path

import torch
from torch.nn import functional as F

from ._runtime.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder
from ._runtime.backend.pytorch.audio_decoder_model import istft_center_true

CHUNK = 192
OVERLAP = 48
SAMPLES_PER_FRAME = 1920


def load_decoder(model_dir, *, device="cuda", half=True):
    decoder = AceMusicFlashAudioDecoder(Path(model_dir) / "decoder", device=device, half=half)
    if decoder.device.type == "cuda" and decoder.half != half:
        raise RuntimeError("Decoder precision mismatch")
    return decoder


def real_endpoints(spec, *, inplace=False):
    """Keep real DC and Nyquist values. Only mutate an exclusively owned spectrum."""
    if not spec.is_complex() or spec.ndim != 3 or spec.shape[1] < 2:
        raise ValueError("Expected complex [channels, bins, frames]")
    result = spec if inplace else spec.clone()
    # A basic slice is a view. Indexing by (0, -1) would zero a temporary copy.
    endpoints = torch.view_as_real(result)[:, ::(spec.shape[1] - 1), :, 1]
    endpoints.zero_()
    if torch.count_nonzero(endpoints) != 0:
        raise RuntimeError("Nonreal spectral endpoints")
    return result


def _blend(n):
    guard = min(4 * min(8, OVERLAP // 4), max(0, (n - 2) // 2))
    mid = .5 - .5 * torch.linspace(0, torch.pi, n - 2 * guard).cos()
    return torch.cat((torch.zeros(guard), mid, torch.ones(guard)))


@torch.inference_mode()
def ola(decoder, z, *, tick=None):
    if z.ndim != 2 or z.shape[1] != 128 or len(z) < 2:
        raise ValueError("Expected [frames, 128]")
    last = max(0, len(z) - CHUNK)
    # Match the CPU complex64 blend order, including an end-aligned final chunk.
    spec = torch.empty(2, 2049, 4 * len(z), dtype=torch.complex64, device="cpu")
    last_end = 0
    for start in list(range(0, last, CHUNK - OVERLAP)) + [last]:
        if tick:
            tick()
        end = min(len(z), start + CHUNK)
        features = z[start:end].T.unsqueeze(0).to(decoder.device)
        heads = decoder.model(features.half() if decoder.half else features)
        stereo = torch.cat(heads, dim=0).float()
        pred = F.pad(torch.complex(stereo[:, 0], stereo[:, 1]).transpose(1, 2), (0, 0, 0, 1)).cpu()
        a, b = 4 * start, 4 * end
        if pred.shape != (2, 2049, b - a):
            raise RuntimeError("Unexpected spectral head dimensions")
        rows = last_end - a
        if rows:
            spec[..., a:last_end].lerp_(pred[..., :rows], _blend(rows).to(spec.dtype))
        spec[..., last_end:b] = pred[..., rows:]
        last_end = b
    return spec


@torch.inference_mode()
def decode(decoder, z, *, tick=None):
    spec = real_endpoints(ola(decoder, z, tick=tick).to(decoder.device), inplace=True)
    length = len(z) * SAMPLES_PER_FRAME
    wave = istft_center_true(spec, 4096, 480, 4096, decoder.window, length).T.contiguous()
    if wave.shape != (length, 2) or wave.dtype != torch.float32 or not torch.isfinite(wave).all():
        raise RuntimeError("Invalid decoded waveform")
    return wave.cpu().numpy()
