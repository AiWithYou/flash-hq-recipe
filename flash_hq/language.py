# SPDX-License-Identifier: Apache-2.0
"""Released BF16 LM, two core visits, fixed-length music stage and per-take checks."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

from ._runtime.options import validate_options
from .selection import diversity, expected_frames, structure


def digest(value):
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(data).hexdigest()


def options(caption, lyrics, duration, seed):
    expected_frames(duration)
    return validate_options(dict(caption=caption, lyrics=lyrics, duration=float(duration), seed=seed,
                                 abc=True, music=True, redo=16, fixed_window=True, streaming=True,
                                 sampler="midpoint", steps=16, cfg_scale=1.))


class LanguageModel:
    """Own the LM and optional one-token CUDA graphs for a sequential batch of prompts."""
    def __init__(self, model_dir, *, tick=None, graphs=True):
        from ._runtime.backend.pytorch.lm_transformers import AceMusicFlashTransformersLM

        self.tick = tick
        self.svc = AceMusicFlashTransformersLM(Path(model_dir) / "lm", device="cuda", dtype="bfloat16")
        svc = self.svc
        if (svc.loop_depth != 2 or svc.config.num_hidden_layers != 32 or svc.weight_precision != "BF16"
                or any(p.requires_grad for p in svc.model.parameters())):
            raise RuntimeError("Unexpected language model configuration")
        self.graph = None
        self.context = None
        if graphs:
            from .graph import DecodeStep
            self.graph = DecodeStep(svc, tick=tick)
            self.context = self.graph.use()
            self.context.__enter__()

    def close(self):
        if self.context:
            self.context.__exit__(None, None, None)
            self.graph = self.context = None
        self.svc.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def generate(self, caption, lyrics, duration, seed, *, exact=False):
        """Only the LM seed and the user-supplied prompt enter the LM."""
        import torch

        opts = options(caption, lyrics, duration, seed)
        state = {}
        events, calls, stops = [], [], []
        svc = self.svc
        first_pick, original_sample = svc.pick, svc.sample

        def pick(logits, stage, recipe, history, generator):
            if self.tick and len(history) % 32 == 0:
                self.tick()
            token = first_pick(logits, stage, recipe, history, generator)
            if stage == "music" and token in svc.stops:
                stops.append(dict(frame=len(history), token=token))
                masked = logits.clone()
                masked[list(svc.stops)] = -torch.inf
                token = first_pick(masked, stage, recipe, history, generator)
            if stage == "music" and not svc.first <= token <= svc.last:
                raise RuntimeError("Music vocabulary violation")
            return token

        def sample(s, **kwargs):
            t = time.perf_counter()
            try:
                return original_sample(s, **kwargs)
            finally:
                calls.append(dict(stage=s["stage"], seed=kwargs["seed"], limit=kwargs["limit"],
                                  seconds=time.perf_counter() - t))

        def emit(event, **fields):
            nonlocal state
            if event == "checkpoint":
                state = fields["state"]
            elif event in ("stage_end", "warning", "retry", "cache"):
                events.append(dict(event=event, **fields))

        svc.pick, svc.sample = pick, sample
        try:
            status = svc.run({"options": opts, "cancel": f"flash-hq-{id(self)}-{seed}.cancel"}, emit)
        finally:
            svc.pick, svc.sample = first_pick, original_sample
        if (status["status"] != "complete" or not state.get("lm_complete")
                or status["music_frames"] != expected_frames(duration)):
            raise RuntimeError("Incomplete music sequence")
        if {c["stage"] for c in calls} != {"plan", "abc", "music"}:
            raise RuntimeError("LM did not execute the complete plan, score and music sequence")
        plan, abc = state["plan"], state.get("abc", "")
        tokens = state["music_tokens"]
        checks = structure(plan, abc, events, duration, exact=exact)
        retries = sum(e["event"] == "retry" for e in events) + state.get("repeat_recoveries", 0)
        return dict(music_tokens=tokens, token_sha256=digest(tokens), suppressed_eos=stops, retries=retries,
                    **diversity(tokens, stops, duration), **checks, lm_seed=seed, music_seed=calls[-1]["seed"],
                    options=opts, plan=plan, abc=abc, metadata=state["metadata"], condition=state["condition"],
                    prefix_sha256=digest(state["prefix"]), condition_sha256=digest(state["condition"]),
                    events=events, calls=calls, depth=2, precision="BF16",
                    stage_seconds={s: sum(c["seconds"] for c in calls if c["stage"] == s)
                                   for s in ("plan", "abc", "music")})
