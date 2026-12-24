# SPDX-License-Identifier: Apache-2.0
"""Console entry point for flash-hq."""
import argparse
import json
from pathlib import Path

from . import __version__, CREDIT, COMMUNITY
from .weights import LICENSE_MESSAGE, require_acceptance


def parser():
    credit = f"{CREDIT}\n{COMMUNITY}"
    p = argparse.ArgumentParser(prog="flash-hq", description="Rank four full-context candidates and write a 48 kHz PCM24 WAV.",
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=credit)
    p.add_argument("--version", action="version", version=f"flash-hq {__version__}\n{credit}")
    p.add_argument("--accept-ace-license", action="store_true", help=LICENSE_MESSAGE)
    p.add_argument("--model-dir", type=Path, help="Verified local model root. Implies offline mode for all assets.")
    p.add_argument("--audiobox-dir", type=Path, help="Separate Audiobox snapshot, defaults to MODEL_DIR/audiobox or HF cache.")
    p.add_argument("--whisper-dir", type=Path, help="Local faster-whisper-large-v3 snapshot.")
    p.add_argument("--whisper-device", choices=("cpu", "cuda"), default="cpu",
                   help="CPU int8 is the reference. With CUDA float16, near-tie candidates may select differently from CPU int8.")
    p.add_argument("--offline", action="store_true", help="Use local directories and cached snapshots only.")
    p.add_argument("--caption", required=True, help="Music description, including the intended arrangement and voice.")
    lyrics = p.add_mutually_exclusive_group()
    lyrics.add_argument("--lyrics", help="Lyrics with line breaks and optional section tags. Default: [Instrumental].")
    lyrics.add_argument("--lyrics-file", type=Path, help="UTF-8 lyric text.")
    p.add_argument("--language", help="Whisper language code, e.g. ja, en. Omit for LM metadata or detection.")
    p.add_argument("--duration", required=True, type=float, help="Requested seconds, rounded to the nearest 25 Hz frame.")
    p.add_argument("--seed", type=int, default=42, help="Root seed for reproducible candidate streams.")
    p.add_argument("--output", required=True, type=Path, help="A new output WAV path.")
    return p


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        require_acceptance(args.accept_ace_license)
        from .pipeline import generate
        lyrics = args.lyrics_file.read_text(encoding="utf-8-sig") if args.lyrics_file else args.lyrics or "[Instrumental]"
        result = generate(args.caption, lyrics, args.duration, args.output, seed=args.seed, language=args.language,
                          model_dir=args.model_dir, audiobox_dir=args.audiobox_dir, whisper_dir=args.whisper_dir,
                          whisper_device=args.whisper_device, offline=args.offline)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        p.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
    return 0
