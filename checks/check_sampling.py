# SPDX-License-Identifier: Apache-2.0
"""Exercise the released full-vocabulary sampler against the music-only projection."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from flash_hq._runtime.backend.pytorch import lm_transformers as lm
from flash_hq._runtime.options import SAMPLING_DEFAULTS
from flash_hq.graph import DecodeStep
from flash_hq.language import LanguageModel


def service(device="cpu", size=64, first=23, last=38):
    svc = object.__new__(lm.AceMusicFlashTransformersLM)
    svc.device, svc.context, svc.stream_text = device, 4096, False
    svc.config = SimpleNamespace(vocab_size=size)
    svc.first, svc.last, svc.stops = first, last, frozenset((7, 3))
    svc.cot_stops, svc.text_limit = {62}, 20
    svc.masks, svc.music_head = {}, None
    svc.model = SimpleNamespace(lm_head=nn.Linear(8, size, bias=False, device=device, dtype=torch.bfloat16))
    return svc


def reference(svc, row, recipe, history):
    row = row.masked_fill(svc.mask("music"), -torch.inf)
    row = lm.penalize(row, history, recipe["penalty"], recipe["window"])
    probs = torch.softmax(row / recipe["temperature"], dim=-1)
    return lm.truncate(probs, recipe["top_p"], recipe["top_k"])


class Sampling(unittest.TestCase):
    @torch.inference_mode()
    def test_cached_head_matches_full_projection_and_falls_back_on_mismatch(self):
        svc = service()
        head = svc._music_head()
        ids = [3, 7, *range(23, 39)]
        self.assertEqual(head.allowed_ids.tolist(), ids)
        self.assertIs(head, svc._music_head())
        hidden = torch.arange(8, dtype=torch.bfloat16).reshape(1, 1, 8)
        ref = svc.model.lm_head(hidden)[:, :, ids]
        self.assertTrue(torch.equal(ref, head(hidden)))
        with patch.object(svc.model.lm_head, "forward", side_effect=AssertionError):
            self.assertTrue(torch.equal(ref, head(hidden)))
        altered = lm._MusicHead(svc.model.lm_head, head.allowed_ids)
        altered.weight.fill_(10)
        self.assertTrue(torch.equal(ref, altered(hidden)))
        self.assertIsNone(altered.weight)
        self.assertTrue(torch.equal(ref, altered(hidden)))

    @torch.inference_mode()
    def test_seeded_draws_probabilities_and_rng_state(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            svc = service(device, 248320, 214000, 246767)
            head = svc._music_head()
            row = torch.randn(248320, generator=torch.Generator().manual_seed(61)).bfloat16().float().to(device)
            row[svc.first:svc.first + 5] = row.new_tensor([-1.5, 3., 3., 4., 4.])
            history = [svc.first, svc.first + 1, svc.last, svc.first + 1, svc.first + 2]
            recipe = SAMPLING_DEFAULTS["music"]
            ref = reference(svc, row, recipe, history)
            a, b = (torch.Generator(device=device).manual_seed(42) for _ in range(2))
            with patch.object(torch, "multinomial", wraps=torch.multinomial) as draw, \
                 patch.object(torch, "sort", wraps=torch.sort) as sort:
                for _ in range(4):
                    token = svc.pick(row, "music", recipe, history, a)
                    probs = draw.call_args.args[0]
                    self.assertTrue(torch.equal(probs.view(torch.int32), ref.view(torch.int32)))
                    self.assertTrue(torch.equal(probs.cumsum(0), ref.cumsum(0)))
                    self.assertEqual(token, int(torch.multinomial(ref, 1, generator=b)))
                self.assertEqual(sort.call_args.args[0].numel(), 32770)
            self.assertTrue(torch.equal(a.get_state(), b.get_state()))
            self.assertEqual(head.allowed_ids.numel(), 32770)

    def test_equal_cutoff_maps_to_lowest_global_ids(self):
        svc = service()
        ids = svc._music_head().allowed_ids
        probs = (~svc.mask("music")).float()
        for p, k in ((1., 4), (.21, 8), (.07, 0), (1., 0)):
            compact = lm.truncate(probs, p, k, allowed_ids=ids)
            self.assertTrue(torch.equal(compact, lm.truncate(probs, p, k)))
        self.assertEqual(lm.truncate(probs, top_k=4, allowed_ids=ids).nonzero().flatten().tolist(), [3, 7, 23, 24])

    def test_music_eos_redraw_uses_original_ids(self):
        svc = service()
        owner = object.__new__(LanguageModel)
        owner.svc, owner.tick = svc, None
        row = torch.full((64,), -torch.inf)
        row[7], row[svc.last] = 100., 0.
        projected = row.index_select(0, svc._music_head().allowed_ids)
        svc._logits = Mock(return_value=projected[None, None])
        cancel = SimpleNamespace(exists=lambda: False)

        def run(job, emit):
            for stage in ("plan", "abc"):
                svc.sample(dict(stage=stage, prefix=[1], ids=[]), seed=7, limit=0, cancel=cancel, emit=emit)
            state = dict(stage="music", prefix=[1], ids=[], music_tokens=[], lm_complete=True,
                         plan="<think>\ncaption: Tune\nduration: 1\n</think>", metadata={}, condition={})
            svc.sample(state, seed=7, limit=25, cancel=cancel, emit=emit)
            emit("checkpoint", state=state)
            return dict(status="complete", music_frames=len(state["music_tokens"]))

        svc.run = run
        with patch("transformers.DynamicCache"):
            result = owner.generate("Tune", "words", 1, 7)
        self.assertEqual(result["music_tokens"], [svc.last - svc.first] * 25)
        self.assertEqual(result["suppressed_eos"], [dict(frame=f, token=7) for f in range(25)])
        self.assertEqual(svc._logits.call_args.args[0].item(), svc.last)

    def test_graph_checks_only_allowed_logits_against_eager_and_restores_service(self):
        svc = service()
        svc.config.layer_types = (["linear_attention"] * 3 + ["full_attention"]) * 8
        svc.config._attn_implementation = "sdpa"
        svc.model.model = SimpleNamespace(layers=[None] * 32)
        head = svc._music_head()
        full = torch.arange(64).reshape(1, 1, -1)
        svc._logits = Mock(return_value=full)
        graph = DecodeStep(svc)
        graph.step = Mock(return_value=full.index_select(-1, head.allowed_ids))
        cache = SimpleNamespace(get_seq_length=lambda: 5, layers=[])
        with graph.use():
            svc._logits(torch.ones(1, 1), cache, head)
            self.assertTrue(graph.checked[0]["logits_exact"])
            self.assertIs(graph.step.call_args.args[2], head)
            self.assertIs(svc._logits(torch.ones(1, 3), cache), full)
        self.assertIs(svc._logits, graph.full)


class TextStages(unittest.TestCase):
    def sample(self, stage, pieces, *, resume=0, stream=False):
        svc = service()
        svc.stream_text = stream
        svc._logits = Mock(return_value=torch.zeros(1, 1, 64))
        svc.pick = Mock(side_effect=range(resume, len(pieces)))
        state = dict(stage=stage, ids=list(range(resume)), prefix=[99])
        widths, events = [], []

        def decode(ids):
            widths.append(len(ids))
            return "".join(pieces[i] for i in ids)

        svc.decode = decode
        with patch("transformers.DynamicCache"):
            result = svc.sample(state, seed=7, limit=len(pieces), cancel=SimpleNamespace(exists=lambda: False),
                                emit=lambda event, **fields: events.append(fields) if event == "delta" else None)
        return result, widths, events

    def test_plan_has_no_per_token_decode_and_worker_keeps_previews(self):
        result, widths, events = self.sample("plan", ["note"] * 64)
        self.assertEqual((result, widths, len(events)), (("stop", 62), [], 63))
        _, _, streamed = self.sample("plan", ["a", "b", "c"], stream=True)
        self.assertEqual([e["text"] for e in streamed], ["a", "ab", "abc"])

    def test_abc_marker_across_tokens_inside_token_and_across_resume(self):
        for parts in (list("</abc>"), ["</", "ab", "c>\n"], ["|</abc>next"], ["|<", "/a", "bc", ">!"]):
            pieces = ["A|"] * 32 + parts + ["unreachable"]
            result, widths, events = self.sample("abc", pieces)
            self.assertEqual((result, len(events)), (("stop", "</abc>"), len(pieces) - 1))
            self.assertLessEqual(max(widths), len("</abc>"))
        result, widths, _ = self.sample("abc", ["|"] * 20 + ["</ab", "c>", "more"], resume=21)
        self.assertEqual((result, widths), (("stop", "</abc>"), [22]))
        self.assertEqual(self.sample("abc", ["<", "/ab", "x>"])[0], ("length", None))
