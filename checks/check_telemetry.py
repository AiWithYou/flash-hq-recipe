# SPDX-License-Identifier: Apache-2.0
"""NVML lifetime, fail-closed fallback and GPU/CPU stage boundaries."""
from contextlib import ExitStack
import ctypes as c
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, Mock, patch

from flash_hq import pipeline, safety


class Telemetry(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(safety, "_nvml", None))
        self.addCleanup(safety._shutdown_nvml)
        self.api = Mock()
        self.api.nvmlInit_v2.return_value = 0
        self.api.nvmlShutdown.return_value = 0
        self.dll = self.enterContext(patch.object(c, "CDLL", return_value=self.api))
        self.smi = self.enterContext(patch.object(safety.subprocess, "check_output", return_value="12345, 13"))

        def handle(index, out):
            c.cast(out, c.POINTER(c.c_void_p))[0] = 2**33 + index
            return 0

        def memory(h, out):
            data = c.cast(out, c.POINTER(safety._Memory)).contents
            data.total = 24 * 2**30
            data.free = (16000 + h.value - 2**33) * 2**20 + 42
            return 0

        def utilization(h, out):
            c.cast(out, c.POINTER(safety._Utilization)).contents.gpu = 27
            return 0

        self.api.nvmlDeviceGetHandleByIndex_v2.side_effect = handle
        self.api.nvmlDeviceGetMemoryInfo.side_effect = memory
        self.api.nvmlDeviceGetUtilizationRates.side_effect = utilization

    def test_cached_init_per_gpu_handles_and_shutdown(self):
        for index in (0, 1, 0, 1):
            self.assertEqual(safety.physical(index), (16000 + index, 27))
        activity = SimpleNamespace(index=0, external=lambda: None, memory_mib=lambda: None, reason="No PDH")
        self.assertEqual(safety.sample(activity).source, "nvml")
        self.api.nvmlInit_v2.assert_called_once()
        self.assertEqual(self.api.nvmlDeviceGetHandleByIndex_v2.call_count, 2)
        self.smi.assert_not_called()
        safety._shutdown_nvml()
        safety._shutdown_nvml()
        self.api.nvmlShutdown.assert_called_once()

    def test_failure_resets_handles_and_falls_back_to_same_device(self):
        self.assertEqual(safety.physical(1), (16001, 27))
        self.api.nvmlShutdown.side_effect = OSError("driver reset")
        with patch.object(self.api, "nvmlDeviceGetMemoryInfo", return_value=15):
            self.assertEqual(safety.physical(1), (12345, 13))
        self.assertIn("--id=1", self.smi.call_args.args[0])
        self.api.nvmlShutdown.assert_called_once()
        self.assertEqual(safety.physical(1), (16001, 27))
        self.assertEqual(self.api.nvmlDeviceGetHandleByIndex_v2.call_count, 2)

    def test_missing_library_and_invalid_fallback_are_not_idle(self):
        self.dll.side_effect = OSError("library missing")
        self.assertEqual(safety.physical(), (12345, 13))
        self.smi.return_value = "17000, 102"
        row = safety.sample(SimpleNamespace(index=0))
        self.assertEqual(row.source, "unavailable")
        self.assertEqual(safety.pause_reason(row), "missing physical sample")

    def test_init_and_utilization_errors(self):
        self.api.nvmlInit_v2.return_value = 3
        self.assertEqual(safety.physical(), (12345, 13))
        self.api.nvmlShutdown.assert_not_called()
        self.api.nvmlInit_v2.return_value = 0
        self.api.nvmlDeviceGetUtilizationRates.side_effect = None
        self.api.nvmlDeviceGetUtilizationRates.return_value = 5
        self.assertEqual(safety.physical(), (12345, 13))
        self.api.nvmlShutdown.assert_called_once()


class Scoring(unittest.TestCase):
    def test_only_cpu_whisper_runs_after_monitor_exit(self):
        for device in ("cpu", "cuda"):
            with self.subTest(device=device), ExitStack() as stack:
                home = Path(stack.enter_context(TemporaryDirectory()))

                def stub(target, value=None):
                    return stack.enter_context(patch(target, return_value=value))

                for name in ("weights", "audiobox", "whisper"):
                    stub("flash_hq.weights.resolve_" + name, home)
                stub("torch.cuda.is_available", True)
                stub("torch.cuda.is_bf16_supported", True)
                stub("torch.cuda.empty_cache")
                stub("flash_hq.pipeline.gc.collect")
                monitor = MagicMock()
                monitor.__enter__.return_value = monitor
                stub("flash_hq.safety.Monitor", monitor)
                lm = MagicMock()
                lm.__enter__.return_value.generate.return_value = dict(music_tokens=[1, 2], condition={}, metadata={})
                stub("flash_hq.language.LanguageModel", lm)
                stub("flash_hq.solver.load_dit")
                stub("flash_hq.solver.solve", (Mock(), {}))
                stub("flash_hq.decoder.load_decoder")
                stub("flash_hq.decoder.decode")
                stub("flash_hq.quality.load_predictor")
                stub("flash_hq.quality.normalize")
                stub("flash_hq.quality.score_array", dict(PQ=1))
                stub("flash_hq.quality.write_listening")
                stub("flash_hq.selection.select", dict(k=0))

                def load(*args):
                    self.assertEqual(monitor.__exit__.called, device == "cpu")

                def align(*args, tick):
                    self.assertEqual(monitor.__exit__.called, device == "cpu")
                    self.assertIs(tick, None if device == "cpu" else monitor.wait_ready)
                    return dict(mean_logp=-.5)

                stub("flash_hq.alignment.load_whisper").side_effect = load
                scoring = stub("flash_hq.alignment.align_track")
                scoring.side_effect = align
                pipeline.generate("Tune", "lyrics", 1, home / "out.wav", whisper_device=device)
                self.assertEqual(scoring.call_count, 4)
                monitor.__exit__.assert_called_once()
                monitor.report.assert_called_once()
