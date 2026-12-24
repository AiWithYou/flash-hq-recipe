# SPDX-License-Identifier: Apache-2.0
"""Pinned snapshots. No model assets or access tokens are part of this distribution."""
from __future__ import annotations

from functools import lru_cache
import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path


ACE = "ACE-Music/ACE-Music-V1-Flash"
AUDIOBOX = "facebook/audiobox-aesthetics"
WHISPER = "Systran/faster-whisper-large-v3"
LICENSE_MESSAGE = (
    "Read the ACE Music v1 Flash Community License Agreement and Exhibit A Acceptable Use Policy (AUP) "
    "in LICENSE-ACE-COMMUNITY.txt. To accept, pass --accept-ace-license or set FLASH_HQ_ACCEPT_ACE_LICENSE=1."
)


@lru_cache(maxsize=1)
def recipe():
    return json.loads(files("flash_hq").joinpath("hq_recipe.json").read_text(encoding="utf-8"))


class LicenseRequired(PermissionError):
    pass


class InvalidCheckpoint(ValueError):
    pass


def require_acceptance(accept=False, *, cache=None):
    """An explicit CLI opt-in is saved per license digest. An environment opt-in is transient."""
    digest = recipe()["models"][ACE]["files"]["LICENSE"]["sha256"]
    receipt = (Path(cache) if cache is not None else Path.home() / ".cache" / "flash_hq") / ("accepted-" + digest)
    if os.environ.get("FLASH_HQ_ACCEPT_ACE_LICENSE") == "1":
        return
    if receipt.is_file() and receipt.read_text("utf8").strip() == digest:
        return
    if not accept:
        raise LicenseRequired(LICENSE_MESSAGE)
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(digest + "\n", encoding="utf-8")


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(directory, repo=ACE):
    """Verify every inference artifact, including tokenizer and configuration data."""
    folder = Path(directory)
    for name, item in recipe()["models"][repo]["files"].items():
        # A repository model card is audit provenance, not a runtime dependency.
        if repo == AUDIOBOX and name == "README.md":
            continue
        p = folder / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing {repo} file {name} in {folder}")
        if ("bytes" in item and p.stat().st_size != item["bytes"]) or _digest(p) != item["sha256"]:
            raise InvalidCheckpoint(f"Checkpoint does not match the pinned revision: {repo}/{name}")
    return folder


def _snapshot(repo, directory=None, *, offline=False, token=None):
    if directory is not None:
        return verify(Path(directory), repo)
    from huggingface_hub import snapshot_download

    model = recipe()["models"][repo]
    allowed = [k for k in model["files"] if k != "README.md"]
    location = snapshot_download(repo_id=repo, revision=model["revision"], allow_patterns=allowed,
                                 local_files_only=offline, token=token)
    return verify(Path(location), repo)


def resolve_weights(model_dir=None, *, accept=False, offline=False, token=None):
    """Download only the specified BF16 LM, DiT, decoder, tokenizer, configs and licenses."""
    require_acceptance(accept)
    return _snapshot(ACE, model_dir, offline=offline, token=token)


def resolve_audiobox(directory=None, *, offline=False, token=None):
    return _snapshot(AUDIOBOX, directory, offline=offline, token=token)


def resolve_whisper(directory=None, *, offline=False, token=None):
    return _snapshot(WHISPER, directory, offline=offline, token=token)
