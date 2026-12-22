import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtWidgets import QApplication

from leech.experiment.experiment import SequenceStep
from leech.experiment.experiment_runner import _RunnerThread

_app = QApplication.instance() or QApplication([])


class _Row:
    def __init__(self, name, device):
        self.name = name
        self.instance = device
        self.device_id = f"id-{name}"

    def __getitem__(self, index):
        if index == 0:
            return self.name
        raise IndexError(index)


class _NativeDevice:
    connected = True
    sample_rate = 1000.0
    channels = []
    buffered_acquisition = True

    def __init__(self, name, prep_delay=0.0, fail_prepare=False):
        self.name = name
        self.prep_delay = prep_delay
        self.fail_prepare = fail_prepare
        self.events = []
        self.closed = False

    def configure(self, **kw):
        pass

    def create_output_sink(self, **kw):
        return None

    def prepare_recording_session(self, path, prefix):
        self.events.append(("prepare", time.perf_counter()))
        if self.prep_delay:
            time.sleep(self.prep_delay)
        if self.fail_prepare:
            raise RuntimeError("prepare failed")

    def start_recording_session(self, path, prefix):
        self.events.append(("record_start", time.perf_counter()))
        return str(Path(path) / prefix)

    def start_acquisition(self):
        self.events.append(("acq_start", time.perf_counter()))

    def stop_acquisition(self):
        self.events.append(("acq_stop", time.perf_counter()))

    def finalize_recording_session(self, folder, duration):
        self.events.append(("finalize", time.perf_counter()))

    def read_data(self):
        return None

    def get_operations(self):
        return []

    def canonical_operation_id(self, operation_id):
        return operation_id

    def close(self):
        self.closed = True


class PrepareBarrierTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def _step(self, device, label):
        return SequenceStep(
            step_id=1,
            action="Stream",
            operation_id="Stream",
            device_name=device.name,
            device_id=f"id-{device.name}",
            parameters={
                "block_label": label,
                "duration_s": 0.12,
                "_start": 0.0,
            },
        )

    def _run(self, rows, steps):
        with tempfile.TemporaryDirectory() as tmp:
            thread = _RunnerThread(rows, steps, Path(tmp))
            started, completed, finished = [], [], []
            thread.step_started.connect(lambda *args: started.append(args))
            thread.step_completed.connect(lambda *args: completed.append(args))
            thread.experiment_finished.connect(lambda ok, msg: finished.append((ok, msg)))
            with patch("leech.experiment.experiment_runner.append_telemetry_line"):
                thread.run()
            self.app.processEvents()
            return started, completed, finished

    def test_concurrent_devices_prepare_before_barrier_and_all_emit_events(self):
        dev_a = _NativeDevice("A", prep_delay=0.05)
        dev_b = _NativeDevice("B")
        rows = [_Row("A", dev_a), _Row("B", dev_b)]
        steps = [self._step(dev_a, "Block A"), self._step(dev_b, "Block B")]

        started, completed, finished = self._run(rows, steps)

        self.assertEqual(finished, [(True, "Completed")])
        self.assertEqual(len(started), 2)
        self.assertEqual({row[1] for row in started}, {"A", "B"})
        self.assertEqual(len(completed), 2)
        prep_ends = [t for name, t in dev_a.events if name == "prepare"]
        prep_ends += [t for event in dev_b.events if event[0] == "prepare" for t in [event[1]]]
        starts = [event[1] for dev in (dev_a, dev_b) for event in dev.events if event[0] == "acq_start"]
        self.assertEqual(len(starts), 2)
        self.assertLess(abs(starts[0] - starts[1]), 0.08)
        self.assertGreaterEqual(min(starts), max(prep_ends))
        for dev in (dev_a, dev_b):
            self.assertIn("finalize", [event[0] for event in dev.events])

    def test_prepare_failure_skips_all_starts_and_finishes_failed(self):
        good = _NativeDevice("A")
        bad = _NativeDevice("B", fail_prepare=True)
        rows = [_Row("A", good), _Row("B", bad)]
        steps = [self._step(good, "A"), self._step(bad, "B")]

        started, completed, finished = self._run(rows, steps)

        self.assertEqual(finished, [(False, "Failed")])
        self.assertEqual(started, [])
        self.assertEqual([e[0] for e in good.events], ["prepare"])
        self.assertNotIn("acq_start", [e[0] for e in good.events])


if __name__ == "__main__":
    unittest.main()
