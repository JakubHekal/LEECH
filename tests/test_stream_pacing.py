import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from leech.device.intan_rhx.device import IntanRHXDevice
from leech.device.mcs_mea.device import McsMEA2100Device
from leech.device.minismu.device import MiniSMUDevice
from leech.device.simulated.device import (
    SimulatedActorDevice,
    SimulatedCombinedDevice,
    SimulatedRecordingDevice,
)
from leech.experiment import experiment_runner as er
from leech.experiment.experiment_runner import _RunnerThread
from leech.experiment.pacing import (
    BUFFERED_POLL_INTERVAL_S,
    stream_poll_delay,
)


class _BufferedFake:
    connected = True
    buffered_acquisition = True
    sample_rate = 1000.0
    channels = []

    def __init__(self):
        self.reads = 0

    def configure(self, **kwargs):
        pass

    def create_output_sink(self, **kwargs):
        return None

    def start_recording_session(self, raw_dir, prefix):
        return "native"

    def start_acquisition(self):
        pass

    def stop_acquisition(self):
        pass

    def read_data(self):
        self.reads += 1
        return np.zeros((1, 200), dtype=np.float32)


class _SingleSampleFake(_BufferedFake):
    buffered_acquisition = False
    sample_rate = 20.0

    def read_data(self):
        self.reads += 1
        return np.zeros((1, 1), dtype=np.float32)


class StreamPacingTest(unittest.TestCase):
    def test_buffered_devices_declare_capability(self):
        self.assertTrue(IntanRHXDevice.buffered_acquisition)
        self.assertTrue(McsMEA2100Device.buffered_acquisition)
        self.assertTrue(SimulatedRecordingDevice.buffered_acquisition)
        self.assertTrue(SimulatedCombinedDevice.buffered_acquisition)
        self.assertFalse(SimulatedActorDevice.buffered_acquisition)
        self.assertFalse(MiniSMUDevice.buffered_acquisition)

    def test_poll_delay_uses_fixed_cadence_for_buffered(self):
        device = _BufferedFake()
        self.assertAlmostEqual(
            stream_poll_delay(device, 200, 1000.0, 0.004),
            BUFFERED_POLL_INTERVAL_S - 0.004,
        )
        self.assertEqual(stream_poll_delay(device, 200000, 1000.0, 0.05), 0.0)

    def test_poll_delay_keeps_sample_pacing_for_single_sample_device(self):
        device = _SingleSampleFake()
        self.assertAlmostEqual(
            stream_poll_delay(device, 1, 20.0, 0.0), 0.05,
        )
        self.assertEqual(stream_poll_delay(device, 0, 20.0, 0.0), 0.01)

    def test_buffered_stream_polls_at_fixed_cadence(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = _BufferedFake()
            thread = _RunnerThread(devices=[], sequence=[], run_path=tmp)
            thread._device_key_by_instance = {id(device): "fake"}
            delivered = []
            thread.data_received.connect(lambda _name, arr: delivered.append(arr.shape[1]))
            with patch.object(er, "append_telemetry_line"):
                thread._run_stream(
                    0, device, "Buffered", {"block_label": "rest", "duration_s": 0.25}, 0.25,
                )
        self.assertGreaterEqual(device.reads, 8)
        self.assertGreaterEqual(len(delivered), 8)

    def test_single_sample_stream_stays_paced_by_sample_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            device = _SingleSampleFake()
            thread = _RunnerThread(devices=[], sequence=[], run_path=tmp)
            thread._device_key_by_instance = {id(device): "fake"}
            delivered = []
            thread.data_received.connect(lambda _name, arr: delivered.append(arr.shape[1]))
            with patch.object(er, "append_telemetry_line"):
                thread._run_stream(
                    0, device, "Single", {"block_label": "rest", "duration_s": 0.26}, 0.26,
                )
        self.assertGreaterEqual(len(delivered), 3)
        self.assertLessEqual(len(delivered), 7)


class MiniSmuFlushTest(unittest.TestCase):
    def test_force_current_flushes_to_duration_samples(self):
        import time
        from leech.device.minismu import operations as smu_ops

        class _Signal:
            def __init__(self):
                self.items = []

            def emit(self, *args):
                self.items.append(args)

        class _Sink:
            def __init__(self):
                self._chunk_samples_written = 0
                self.closed = False

            def append_data(self, arr, marker_info=None):
                self._chunk_samples_written += arr.shape[1]

            def close(self):
                self.closed = True

        class _Dev:
            connected = True
            sample_rate = 10.0
            channels = []
            buffered_acquisition = False

            def __init__(self):
                self.reads = 0
                self.sink = None
                self.writes = []

            def configure(self, **kw):
                pass

            def create_output_sink(self, **kw):
                self.sink = _Sink()
                return self.sink

            def start_acquisition(self):
                pass

            def stop_acquisition(self):
                pass

            def write_output(self, ch, value):
                self.writes.append(value)

            def read_data(self):
                self.reads += 1
                time.sleep(0.16)
                return np.array([[0.001], [1e-9]], dtype=np.float32)

        class _Runner:
            _abort = False
            _paused = False

            def __init__(self, root):
                self._run_path = Path(root)
                self.data_received = _Signal()
                self.errors = []

            def _raw_device_key(self, device, name):
                return "smu"

            def _report_error(self, name, message):
                self.errors.append((name, message))

        with tempfile.TemporaryDirectory() as tmp:
            dev = _Dev()
            runner = _Runner(tmp)
            with patch.object(smu_ops, "append_telemetry_line"):
                smu_ops.force_current(
                    runner, 0, dev, "SMU",
                    {"current": -10.0, "channel": 1, "duration_s": 0.31},
                    0.31,
                )
        self.assertEqual(runner.errors, [])
        self.assertEqual(dev.reads, 3)
        self.assertEqual(dev.sink._chunk_samples_written, 3)
        self.assertTrue(dev.sink.closed)


if __name__ == "__main__":
    unittest.main()
