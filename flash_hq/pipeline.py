# SPDX-License-Identifier: Apache-2.0
"""Public, sequential, single-process inference on unmodified model checkpoints."""
from __future__ import annotations

from contextlib import ExitStack
import gc
import hashlib
from pathlib import Path
import time
import warnings


def derived_seed(base, purpose, k):
    h = hashlib.sha256(f"{base}|{purpose}|{k}".encode()).hexdigest()
    return int(h[:8], 16) % 1900000000 + 10000000


def generate(caption, lyrics, duration, output, *, seed=42, language=None, model_dir=None, audiobox_dir=None,
             whisper_dir=None, whisper_device="cpu", accept=False, offline=False, token=None):
    from .weights import resolve_weights, resolve_audiobox, resolve_whisper
    from .selection import expected_frames, select
    from .alignment import align_track, clean_lines, load_whisper

    expected_frames(duration)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    if output.suffix.lower() != ".wav":
        raise ValueError("Choose a .wav file for the output")
    vocal = language != "zxx" and bool(clean_lines(lyrics))
    if not vocal:
        warnings.warn("Instrumental or no sung lines. Ranking by PQ only.", RuntimeWarning, stacklevel=2)
    offline = offline or model_dir is not None
    models = resolve_weights(model_dir, accept=accept, offline=offline, token=token)
    if audiobox_dir is None and (models / "audiobox").is_dir():
        audiobox_dir = models / "audiobox"
    audio_assets = resolve_audiobox(audiobox_dir, offline=offline, token=token)
    whisper_assets = None
    if vocal:
        try:
            whisper_assets = resolve_whisper(whisper_dir, offline=offline, token=token)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            warnings.warn(f"Whisper snapshot unavailable ({exc}). Using PQ only.", RuntimeWarning, stacklevel=2)

    import torch
    from .language import LanguageModel
    from .solver import load_dit, solve
    from .decoder import load_decoder, decode
    from .quality import load_predictor, normalize, score_array, write_listening
    from .safety import Monitor

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA device with BF16 support is required")
    t0 = time.perf_counter()
    rows = []

    def release():
        gc.collect()
        torch.cuda.empty_cache()

    def pause(reason, sample):
        warnings.warn(f"Pausing GPU work: {reason}. Free MiB: {sample['free_mib']}", RuntimeWarning)

    with ExitStack() as gpu:
        monitor = gpu.enter_context(Monitor(on_pause=pause))
        monitor.wait_ready(minimum=16384)
        with LanguageModel(models, tick=monitor.wait_ready) as lm:
            for k in range(4):
                row = lm.generate(caption, lyrics, duration, derived_seed(seed, "lm", k))
                rows.append(dict(**row, name="song", k=k, noise="A", noise_seed=derived_seed(seed, "A", k)))
        release()
        dit = load_dit(models)
        latents = []
        for row in rows:
            z, _ = solve(dit, row["music_tokens"], row["condition"], row["noise_seed"], tick=monitor.wait_ready)
            latents.append(z.cpu())
        del dit, z
        release()
        decoder = load_decoder(models, half=True)
        audio = [decode(decoder, z, tick=monitor.wait_ready) for z in latents]
        del decoder, latents
        release()
        predictor = load_predictor(audio_assets)
        for row, pcm in zip(rows, audio, strict=True):
            monitor.wait_ready()
            row.update(score_array(predictor, normalize(pcm)))
        del predictor
        release()
        if whisper_assets is not None:
            tick = monitor.wait_ready
            if whisper_device == "cpu":
                # All GPU models have been released. Join the poller before CPU scoring.
                gpu.close()
                tick = None
            try:
                model = load_whisper(whisper_assets, whisper_device)
                for row, pcm in zip(rows, audio, strict=True):
                    lang = language or row["metadata"].get("language")
                    result = align_track(model, pcm, lyrics, lang, tick=tick)
                    row["whisper_lyric_logp"] = result["mean_logp"]
            except (ImportError, OSError, RuntimeError, ValueError, AttributeError, IndexError) as exc:
                warnings.warn(f"Whisper alignment unavailable ({exc}). Using PQ only.", RuntimeWarning, stacklevel=2)
    choice = select(rows, vocal)
    output.parent.mkdir(parents=True, exist_ok=True)
    export = write_listening(output, audio[choice["k"]])
    return dict(path=str(output), choice=choice, seconds=time.perf_counter() - t0, export=export,
                telemetry=monitor.report(), seed=seed)
