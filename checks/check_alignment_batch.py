# SPDX-License-Identifier: Apache-2.0
"""Whisper alignment checks using synthetic inputs and no model downloads."""
from importlib.util import find_spec
import math
import statistics
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import weakref

import numpy as np

from flash_hq import alignment as al


class Tokenizer:
    sot_sequence = [1, 2, 3]

    def __init__(self, *args, **kwargs):
        pass

    def encode(self, text):
        return list(map(ord, text))

    def decode(self, ids):
        return "".join(map(chr, ids))


class Whisper:
    hf_tokenizer = None

    def __init__(self):
        self.model = self
        self.encodings = []
        self.calls = []

    def feature_extractor(self, wave, padding):
        return np.zeros((2, len(wave) // 160), np.float32)

    def encode(self, features):
        enc = np.full((1, 4, 3), len(self.encodings), np.float32)
        self.encodings.append(weakref.ref(enc))
        return enc

    @staticmethod
    def probabilities(chunk, seq):
        # Distinguish equal-length spans and make the optimum depend on the audio.
        seed = (chunk + 1) * sum(seq) + 7 * seq[-1]
        return [((seed + 3 * k + token) % 97 + 1) / 100 for k, token in enumerate(seq)]

    def align(self, enc, prompt, tokens, frames):
        size = len(tokens)
        chunk = int(enc[0, 0, 0])
        if enc.shape != (size, 4, 3) or not np.all(enc == chunk) or enc.dtype != np.float32:
            raise AssertionError("Wrong encoder shape, type or chunk")
        if prompt != Tokenizer.sot_sequence or frames != ([3000] * size if size > 1 else 3000):
            raise AssertionError("Wrong control tokens or frame count")
        self.calls.append((chunk, tokens))
        return [SimpleNamespace(text_token_probs=self.probabilities(chunk, seq)) for seq in tokens]


class AlignmentBatch(unittest.TestCase):
    def track(self, model, count=30, *, seconds=90, width=2, batch=al.ALIGN_BATCH_SIZE, tick=None):
        lyrics = "\n".join(str(i).zfill(width) for i in range(count))
        pcm = np.broadcast_to(np.zeros((1, 2), np.float32), (48000 * seconds, 2))
        with patch.dict(sys.modules, {"faster_whisper.tokenizer": SimpleNamespace(Tokenizer=Tokenizer)}), \
             patch.object(al, "waveform", lambda x: x[::3, 0]), patch.object(al, "ALIGN_BATCH_SIZE", batch):
            return al.align_track(model, pcm, lyrics, "en", tick=tick)

    def test_full_grid_sorted_batches_restore_scalar_scores_and_path(self):
        scalar, batched = Whisper(), Whisper()
        expected = self.track(scalar, batch=1)
        ticks = []
        result = self.track(batched, tick=lambda: ticks.append(1))
        self.assertEqual(result, expected)
        self.assertEqual(result["align_calls"], 99)  # Logical edges, independent of batching.
        self.assertEqual(len(scalar.calls), 99)
        self.assertEqual(len(batched.calls), 14)  # 11 batches and 3 scalar winner checks.
        self.assertEqual(len(ticks), 3 + len(batched.calls))
        self.assertEqual(len(batched.encodings), 3)
        self.assertTrue(all(ref() is None for ref in batched.encodings))
        def spans(calls, i):
            return [seq for chunk, group in calls if chunk == i for seq in group]

        batches, winners = batched.calls[:-3], batched.calls[-3:]
        for i in range(3):
            self.assertEqual(spans(batches, i), sorted(spans(scalar.calls, i), key=len))
            a, b = result["chunks"][i]["token_span"]
            self.assertEqual(winners[i], (i, [result["token_ids"][a:b]]))
        self.assertNotEqual(spans(batches, 1), spans(scalar.calls, 1))
        self.assertTrue(all(len(group) == 9 for _, group in batches))

    def test_winner_scores_use_scalar_probabilities(self):
        class Rounding(Whisper):
            def align(self, enc, prompt, tokens, frames):
                results = super().align(enc, prompt, tokens, frames)
                if len(tokens) > 1:
                    for row in results:
                        row.text_token_probs = [p * .999 for p in row.text_token_probs]
                return results

        self.assertEqual(self.track(Rounding()), self.track(Whisper(), batch=1))

    def test_partial_batches_ties_and_subdivided_chunks(self):
        for count, width, scale in [(6, 2, 1), (15, 2, 1), (90, 15, 2)]:
            with self.subTest(count=count):
                model = Whisper()
                result = self.track(model, count, width=width)
                self.assertEqual(result, self.track(Whisper(), count, width=width, batch=1))
                self.assertEqual(result["subspans_per_chunk"], scale)
                self.assertEqual(len(model.encodings), 3)
                self.assertTrue(all(0 < len(seq) < al.TOKEN_LIMIT for _, group in model.calls for seq in group))
                if count == 6:
                    self.assertEqual([len(g) for _, g in model.calls[:4]], [4, 9, 1, 4])
                if count == 15:
                    self.assertEqual(len(model.calls[8][1]), 8)
        with patch.object(Whisper, "probabilities", staticmethod(lambda chunk, seq: [1.] * len(seq))):
            self.assertEqual(self.track(Whisper())["boundaries"], [0, 6, 16, 30])

    def test_single_chunk_keeps_scalar_and_native_mean(self):
        model = Whisper()
        result = self.track(model, seconds=35)
        self.assertEqual((result["mode"], result["audio_bounds"]), ("linear", [0, 3500]))
        self.assertEqual(len(model.calls), 1)
        self.assertEqual(model.calls[0][1], [result["token_ids"]])
        expected = statistics.mean(map(math.log, model.probabilities(0, result["token_ids"])))
        self.assertEqual(result["mean_logp"], expected)
        self.assertEqual(result["chunks"][0]["mean_logp"], expected)

    def test_empty_and_unreachable_spans(self):
        model = Whisper()
        with self.assertRaises(al.AlignmentUnavailable):
            self.track(model, count=0)
        self.assertFalse(model.encodings or model.calls)
        with self.assertRaises(ValueError):
            al.monotone([0, 1, 1, 3], 2, self.fail)
        cuts = [0, 200, 300, 500, 510, 530, 700, 750]
        seen = []

        def group(i, spans):
            seen.extend((i, a, b) for a, b in spans)
            return [a - b for a, b in spans]

        result = al._monotone(cuts, 3, group)
        self.assertEqual(result, al.monotone(cuts, 3, lambda i, a, b: a - b))
        self.assertTrue(all(0 < b - a < al.TOKEN_LIMIT and (i != 1 or a < 440) for i, a, b in seen))

    def test_unsupported_batches_retry_once_then_use_single_spans(self):
        expected = self.track(Whisper(), batch=1)
        for failure in (TypeError, RuntimeError, "short"):
            with self.subTest(failure=failure):
                model = Whisper()
                attempts = []

                def align(enc, prompt, tokens, frames):
                    if len(tokens) > 1:
                        attempts.append(len(tokens))
                        if failure == "short":
                            return [SimpleNamespace(text_token_probs=[])]
                        raise failure("single inputs only")
                    return Whisper.align(model, enc, prompt, tokens, frames)

                model.align = align
                self.assertEqual(self.track(model), expected)
                self.assertEqual(attempts, [9])
                self.assertEqual(len(model.calls), 99)

    def test_invalid_probabilities_and_monitor_errors_propagate(self):
        for value in (float("nan"), -0.1, 1.1, None, "short"):
            def invalid(chunk, seq):
                return [] if value == "short" else [value] * len(seq)

            with self.subTest(value=value), patch.object(Whisper, "probabilities", staticmethod(invalid)):
                with self.assertRaises(al.AlignmentUnavailable):
                    self.track(Whisper())
        model = Whisper()

        def stop():
            if model.encodings:
                raise RuntimeError("monitor stopped")

        with self.assertRaisesRegex(RuntimeError, "monitor stopped"):
            self.track(model, tick=stop)
        self.assertFalse(model.calls)

    def test_incompatible_encoder_shapes(self):
        for value in (object(), np.ones((2, 3)), np.ones((2, 3, 4)), np.ones((1, 0, 3))):
            self.assertIsNone(al._repeat_encoder(value, 2))

    @unittest.skipUnless(find_spec("ctranslate2"), "CTranslate2 unavailable")
    def test_storage_view(self):
        # Isolate CT2's optional Transformers imports from unittest.assertWarns' module scan.
        code = """
import ctranslate2 as ct
import numpy as np
from flash_hq.alignment import _repeat_encoder

data = np.arange(12, dtype=np.float32).reshape(1, 4, 3)
repeated = _repeat_encoder(ct.StorageView.from_array(data), 3)
if not isinstance(repeated, ct.StorageView) or repeated.device != "cpu":
    raise AssertionError("Expected a CPU StorageView")
np.testing.assert_array_equal(np.asarray(repeated), data.repeat(3, axis=0), strict=True)
"""
        subprocess.run([sys.executable, *(["-O"] * sys.flags.optimize), "-B", "-c", code], check=True)

    def test_tensor(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch unavailable")
        data = torch.arange(12, dtype=torch.float16).reshape(1, 4, 3)
        repeated = al._repeat_encoder(data, 3)
        torch.testing.assert_close(repeated, data.expand(3, -1, -1))


if __name__ == "__main__":
    unittest.main()
