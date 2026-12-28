# SPDX-License-Identifier: Apache-2.0
from contextlib import contextmanager
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import warnings

import numpy as np
import torch

from flash_hq import CREDIT, COMMUNITY
from flash_hq.alignment import (AlignmentUnavailable, _plan, boundary_grid, chunk_bounds, clean_lines,
                                prepare_mel, monotone, token_lines, whisper_lyric_logp, align_track)
from flash_hq.baseline import child_environment
from flash_hq.decoder import real_endpoints, load_decoder, ola
from flash_hq.language import options
from flash_hq.metrics import dynamics, measure
from flash_hq.quality import write_listening
from flash_hq.selection import expected_frames, diversity, structure, select, rejection
from flash_hq.solver import full_noise, solve
from flash_hq.safety import Activity, sample, pause_reason, TelemetryError
from flash_hq.weights import (require_acceptance, LicenseRequired, recipe, verify, InvalidCheckpoint,
                              ACE, AUDIOBOX, WHISPER, _snapshot)
from flash_hq._runtime.lm.contract import code_generation_budget

HERE = Path(__file__).resolve().parents[1]


@contextmanager
def pq_warning(case):
    # assertWarns scans every module's warning registry, importing optional vision
    # backends through Transformers' lazy modules when the DiT tests are loaded.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        yield
    case.assertTrue(any(issubclass(w.category, RuntimeWarning) and "Using PQ only" in str(w.message)
                        for w in caught), "Missing PQ fallback warning")


class CharacterTokenizer:
    def __init__(self, *a, **kw):
        self.sot_sequence = [1, 2, 3]

    def encode(self, s):
        return list(map(ord, s))

    def decode(self, ids):
        return "".join(map(chr, ids))


class FakeWhisper:
    def __init__(self):
        self.model = self
        self.hf_tokenizer = None
        self.lengths = []
        self.detected = 0
        self.encoded = 0

    def feature_extractor(self, wave, padding):
        return np.zeros((128, len(wave) // 160), "float32")

    def encode(self, x):
        self.encoded += 1
        if x.shape != (128, 3000):
            raise ValueError(x.shape)
        return self.encoded

    def detect_language(self, enc):
        self.detected += 1
        return [[("<|ja|>", .9)]]

    def align(self, enc, prompt, ids, frames):
        self.lengths.append((len(ids[0]), frames))
        return [type("Result", (), {"text_token_probs": [.5] * len(ids[0])})()]


class Structural(unittest.TestCase):
    def test_dynamic_grid_and_plans(self):
        for duration in (8, 29.92, 35.2, 36.04, 90, 90.03, 180):
            n = round(duration * 25)
            self.assertEqual(expected_frames(duration), n)
            self.assertEqual(code_generation_budget(duration), n)
            self.assertEqual(diversity(list(range(n)), [], duration)["max_run"], 1)
            plan = f"<think>\ncaption: One voice\nduration: {duration}\n</think>"
            self.assertTrue(structure(plan, "", [], duration, exact=True)["plan_valid"])
            self.assertTrue(structure(plan, "", [], duration + .1)["plan_valid"])
            self.assertFalse(structure(plan, "", [], duration + .1, exact=True)["plan_valid"])
            self.assertFalse(structure(plan, "", [], duration + .101)["plan_valid"])
            with self.assertRaises(ValueError):
                diversity(list(range(n - 1)), [], duration)
        for d in (-1, 0, 601, math.nan):
            with self.assertRaises(ValueError):
                expected_frames(d)

    def test_defaults(self):
        o = options("An arrangement", "[Instrumental]", 90., 88)
        self.assertEqual(o["duration"], 90.)
        self.assertTrue(o["fixed_window"] and o["abc"] and o["music"])
        self.assertEqual(o["sampling"]["music"]["top_k"], 100)

    def pool(self):
        return [dict(name="one", k=k, noise="A", PQ=8 + .1 * k, whisper_lyric_logp=-k,
                     plan_valid=True, abc_valid=True, retries=0, early_eos=0, max_run=1) for k in range(4)]

    def test_selection_frozen(self):
        rows = self.pool()
        result = select(rows, True)
        self.assertEqual(result["k"], 0)
        self.assertAlmostEqual(result["rank_inputs"][3]["S_A"], 8.3 - .75)
        self.assertEqual(select(rows, False)["k"], 3)
        self.assertEqual(select(rows, True, "S_pq")["k"], 3)
        rows[1]["whisper_lyric_logp"] = None
        with pq_warning(self):
            self.assertEqual(select(rows, True)["k"], 3)
        rows[1]["noise"] = "B"
        with self.assertRaises(ValueError):
            select(rows, False)

    def test_rejection_and_severity(self):
        r = self.pool()
        r[0]["max_run"] = 15
        r[1].update(max_run=16)
        r[2].update(plan_valid=False, abc_valid=False)
        r[3].update(early_eos=1, retries=1)
        self.assertEqual(rejection(r[1]), ["max_run"])
        self.assertEqual(select(r, False)["k"], 0)
        r[0]["retries"] = 2
        result = select(r, False)
        self.assertTrue(result["fallback"])
        self.assertEqual(result["k"], 1)
        self.assertEqual(result["eligible"], 0)


class Audio(unittest.TestCase):
    def test_endpoints_preserve_real_nyquist(self):
        x = torch.complex(torch.ones(2, 12, 6), torch.ones(2, 12, 6) * 2)
        z = real_endpoints(x)
        self.assertTrue(torch.equal(x.real, z.real))
        self.assertEqual(int(torch.count_nonzero(z[:, [0, -1]].imag)), 0)
        self.assertTrue(torch.equal(x[:, 1:-1], z[:, 1:-1]))
        self.assertTrue(bool(torch.all(x.imag == 2)))

    def test_precision_no_env_leak(self):
        with patch.dict(os.environ, {"ACEMUSIC_DECODER_HALF": "0"}):
            with patch("flash_hq.decoder.AceMusicFlashAudioDecoder") as ctor:
                ctor.return_value.half = True
                load_decoder(Path("weights"), half=True)
                self.assertIs(ctor.call_args.kwargs["half"], True)
                self.assertEqual(os.environ["ACEMUSIC_DECODER_HALF"], "0")
            env = child_environment()
            self.assertNotIn("ACEMUSIC_DECODER_HALF", env)
            self.assertEqual(os.environ["ACEMUSIC_DECODER_HALF"], "0")
        self.assertNotIn("ACEMUSIC_DECODER_HALF", child_environment({"acemusic_decoder_half": "1"}))

    def test_noise(self):
        for frames in (877, 880, 2250):
            a = full_noise(frames, 1313)
            self.assertTrue(torch.equal(a, full_noise(frames, 1313, "released")))
            self.assertEqual(a.shape, (frames, 128))
        b = full_noise(880, 1313, "window_owner")
        self.assertTrue(torch.equal(b[752:], b[240:368]))
        self.assertFalse(torch.equal(b, full_noise(880, 1313)))
        with self.assertRaises(ValueError):
            full_noise(2250, 1313, "window_owner")

    def test_solver_count_and_odd_length(self):
        class Net:
            def prepare_window(self, *args):
                return ()
        class Tiny:
            device = "cpu"
            silence = torch.zeros(4, 128)
            model = Net()
            settings = dict(apg_momentum=-.75, apg_norm_threshold=2.5, apg_eta=0.)
            def _conditions(self, condition):
                return (None, None), {}
        with patch("flash_hq.solver._stem", side_effect=lambda n, x, *a: x) as stem, \
             patch("flash_hq.solver._tail", side_effect=lambda n, x, enabled: x * .01) as tail:
            y, meta = solve(Tiny(), list(range(25)), {}, 8)
        self.assertEqual(y.shape, (25, 128))
        self.assertEqual((stem.call_count, tail.call_count, meta["nfe"]), (32, 64, 64))

    def test_ola_dynamic(self):
        class Constant:
            device = "cpu"
            half = True
            def model(self, x):
                if x.dtype != torch.float16:
                    raise ValueError("decoder precision")
                head = torch.ones(1, 2, x.shape[-1] * 4, 2048, dtype=torch.float16)
                return head, head
        for n in (32, 192, 211, 337):
            spec = ola(Constant(), torch.zeros(n, 128))
            self.assertEqual(spec.shape, (2, 2049, 4 * n))
            self.assertTrue(torch.all(spec[:, :-1] == 1 + 1j))

    def test_active_region_and_export(self):
        rng = np.random.default_rng(11)
        x = rng.standard_normal((48000 * 6, 2)).astype(np.float32) * .03
        silence = np.zeros_like(x)
        direct = measure(x)
        combined = dynamics(np.concatenate([silence, x]))
        self.assertLess(combined["active_fraction"], .56)
        self.assertGreater(combined["active_fraction"], .49)
        self.assertAlmostEqual(direct["PLR"], combined["PLR"], delta=.3)
        self.assertAlmostEqual(direct["crest_active"], combined["crest_active"], delta=.3)
        for k in ("PLR", "crest_active", "LRA", "high_line25", "corr", "flat"):
            self.assertTrue(math.isfinite(direct[k]))
        with self.assertRaises(ValueError):
            dynamics(silence)
        with tempfile.TemporaryDirectory() as home:
            data = write_listening(Path(home) / "noise.wav", x)
            self.assertAlmostEqual(data["lufs"], -19, delta=.003)
            self.assertEqual(data["subtype"], "PCM_24")


class Alignment(unittest.TestCase):
    def test_mel_transitions(self):
        for f, n in [(1, 1), (2999, 1), (3000, 1), (3001, 1), (3520, 1), (3600, 1),
                     (3601, 2), (7040, 2), (7041, 3), (9000, 3), (10560, 3)]:
            cuts = chunk_bounds(f)
            self.assertEqual(len(cuts), n + 1)
            self.assertEqual(cuts[-1], f)
            self.assertLessEqual(np.ptp(np.diff(cuts)), 1)
            if n > 1:
                self.assertLessEqual(max(np.diff(cuts)), 3520)
        rng = np.random.default_rng(79)
        for n in (1500, 3000, 3001, 3520, 3600):
            x = rng.normal(size=(2, n)).astype("float32")
            f, length = prepare_mel(x, segmented=False)
            self.assertEqual(f.shape, (2, 3000))
            self.assertEqual(length, min(n, 3000))
            if n <= 3000:
                np.testing.assert_array_equal(f[:, :n], x)
                self.assertEqual(np.count_nonzero(f[:, n:]), 0)
            else:
                pos = np.linspace(0, n - 1, 3000)
                j = np.floor(pos).astype("int32")
                a = (pos - j).astype("float32")
                np.testing.assert_array_equal(f, x[:, j] * (1 - a) + x[:, np.minimum(j + 1, n - 1)] * a)

    def test_exact_dp_against_brute_force(self):
        cuts = [0, 2, 8, 17, 20, 32, 48, 56, 60, 71, 82, 100, 108, 125, 156, 160]
        grid = boundary_grid(cuts, 3)
        self.assertLessEqual(max(map(len, grid)), 9)
        def score(i, a, b):
            return -float((a - [0, 48, 108][i])**2 + (b - [48, 108, 160][i])**2 + (b - a) * .3)
        result = monotone(cuts, 3, score)
        values = [sum(score(i, cuts[a], cuts[b]) for i, (a, b) in enumerate(zip(u, u[1:])))
                  for u in itertools.product(*grid) if all(a < b for a, b in zip(u, u[1:]))]
        self.assertAlmostEqual(result["mean_logp"], max(values) / 160)
        self.assertEqual(result["boundaries"], [0, 6, 12, 15])
        self.assertEqual(sum(x["tokens"] for x in result["chunks"]), 160)

    def test_token_guard_and_lossless_splits(self):
        self.assertEqual(clean_lines("[Verse]\n  one  two \n\n[End]"), ["one two"])
        t = CharacterTokenizer()
        self.assertEqual(monotone([0, 439], 1, lambda *a: -1.)["tokens"], 439)
        with self.assertRaises(AlignmentUnavailable):
            monotone([0, 440], 1, lambda *a: -1.)
        for text in ("あ" * 910, "word " * 120, "a b c d", "abc" * 147):
            ids, cuts, mul = _plan(t, [text.strip()], [0, 2000, 4000, 6000])
            res = monotone(cuts, 3 * mul, lambda i, a, b: -(b - a))
            self.assertTrue(all(0 < x["tokens"] < 440 for x in res["chunks"]))
            self.assertEqual(res["mean_logp"], -1)
            self.assertEqual(t.decode(ids), " " + text.strip())
        with self.assertRaises(AlignmentUnavailable):
            token_lines(t, ["a"], 9)

    def test_encoder_once_detection_and_fallback(self):
        model = FakeWhisper()
        fake = type("FakeModule", (), {"Tokenizer": CharacterTokenizer})
        with patch.dict(sys.modules, {"faster_whisper.tokenizer": fake}):
            z = align_track(model, np.zeros((48000 * 90, 2), np.float32), "[Tag]\naa\nbb\ncc\ndd\nee\nff")
            self.assertEqual(model.encoded, 3)
            self.assertEqual(model.detected, 1)
            self.assertAlmostEqual(z["mean_logp"], math.log(.5))
            self.assertEqual(z["language"], "ja")
            z = align_track(model, np.zeros((48000 * 2, 2), np.float32), "音" * 920, "ja")
            self.assertEqual(z["encodes"], 1)
            self.assertTrue(all(n < 440 for n, f in model.lengths))
            self.assertTrue(all(n["tokens"] < 440 for n in z["chunks"]))
            with pq_warning(self):
                self.assertIsNone(whisper_lyric_logp(model, None, "[Instrumental]"))
            with pq_warning(self):
                self.assertIsNone(whisper_lyric_logp(None, np.zeros((48000, 2), np.float32), "hello"))


class Safeguards(unittest.TestCase):
    def test_pdh_retry_and_fallback(self):
        class Fake:
            def __init__(self, pattern):
                self.calls = 0
            def read(self):
                self.calls += 1
                if self.calls <= 2:
                    raise TelemetryError("empty")
                return [("pid_123456789_luid_00_phys_0_eng_5_engtype_Compute_0", 18.)]
            def close(self):
                pass
        sleeps = []
        act = Activity(counter=Fake, wait=sleeps.append)
        s = sample(act, lambda i: (16000, 100))
        self.assertEqual((s.source, s.external), ("pdh", 18.))
        self.assertFalse(pause_reason(s))
        self.assertEqual(len(sleeps), 2)
        act.engines.read = lambda: []
        s = sample(act, lambda i: (16000, 98))
        self.assertEqual(s.source, "nvidia-smi")
        self.assertTrue(pause_reason(s))
        self.assertTrue(pause_reason(sample(act, lambda i: (8150, 0))))
        self.assertFalse(pause_reason(sample(act, lambda i: (18000, 4))))
        self.assertTrue(pause_reason(sample(act, lambda i: (_ for _ in ()).throw(OSError("missing")))))
        act.close()

    def test_invalid_pdh_setup(self):
        def bad(*a):
            raise OSError("PDH unavailable")
        act = Activity(counter=bad, wait=lambda _: None)
        self.assertEqual(sample(act, lambda i: (12000, 0)).source, "nvidia-smi")

    def test_attribution(self):
        env = {**os.environ, "PYTHONPATH": str(HERE), "PYTHONIOENCODING": "utf-8"}
        for option in ("--help", "--version"):
            data = subprocess.check_output([sys.executable, "-B", "-m", "flash_hq", option],
                                           cwd=HERE, env=env, encoding="utf-8")
            self.assertIn(CREDIT, data)
            self.assertIn(COMMUNITY, data)
        self.assertEqual((HERE / "hq_recipe.json").read_bytes(), (HERE / "flash_hq/hq_recipe.json").read_bytes())
        self.assertEqual(hashlib.sha256((HERE / "LICENSE-ACE-COMMUNITY.txt").read_bytes()).hexdigest(),
                         recipe()["models"][ACE]["files"]["LICENSE"]["sha256"])
        self.assertEqual(len(recipe()["models"][ACE]["files"]), 20)
        self.assertEqual(len(recipe()["models"][WHISPER]["files"]), 5)

    def test_license_and_corrupt_snapshot(self):
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"FLASH_HQ_ACCEPT_ACE_LICENSE": ""}):
            with self.assertRaises(LicenseRequired):
                require_acceptance(cache=home)
            require_acceptance(True, cache=home)
            require_acceptance(cache=home)
            (Path(home) / "LICENSE").write_text("corrupted")
            with self.assertRaises(InvalidCheckpoint):
                verify(home)
        with tempfile.TemporaryDirectory() as home, patch.dict(os.environ, {"FLASH_HQ_ACCEPT_ACE_LICENSE": "1"}):
            require_acceptance(cache=home)
            self.assertFalse(list(Path(home).iterdir()))

    def test_download_is_pinned_and_filtered(self):
        from unittest.mock import Mock
        hub = Mock()
        hub.snapshot_download.return_value = "local"
        with patch.dict(sys.modules, {"huggingface_hub": hub}), patch("flash_hq.weights.verify") as verify_local:
            _snapshot(ACE, offline=True, token=True)
            args = hub.snapshot_download.call_args.kwargs
            self.assertEqual(args["repo_id"], ACE)
            self.assertEqual(args["revision"], "24af681c6be59f85cca8213a898de2e0b854ea04")
            self.assertTrue(args["local_files_only"] and args["token"])
            patterns = args["allow_patterns"]
            self.assertEqual({p for p in patterns if p.endswith(".safetensors")}, {
                "lm/model.safetensors", "lm/loop/weights.safetensors", "dit/weights.safetensors",
                "decoder/weights.safetensors"})
            self.assertFalse(any("*" in p or "audiobox" in p for p in patterns))
            verify_local.assert_called_once_with(Path("local"), ACE)


if __name__ == "__main__":
    unittest.main()
