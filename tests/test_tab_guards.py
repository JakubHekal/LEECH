import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtWidgets import QApplication


def _chunk(rng, n, spikes=()):
    y = (rng.standard_normal((1, n)) * 8.0).astype(np.float32)
    for p in spikes:
        y[0, p:p + 20] += -400.0
    return y


class TabGuardTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_intan_single_flight_prevents_double_count(self):
        from leech.device.intan_rhx.tab import IntanDeviceTab

        tab = IntanDeviceTab(sample_rate=20000.0, num_channels=1)
        calls = []
        tab._proc_worker.schedule = lambda fn, *a, **k: calls.append((fn, a, k))
        rng = np.random.default_rng(3)
        try:
            tab.on_data(_chunk(rng, 4000, spikes=(1000,)))
            tab.on_data(_chunk(rng, 4000, spikes=(1000,)))
            # Second chunk arrived while first task unapplied: no schedule.
            self.assertEqual(len(calls), 1)
            self.assertTrue(tab._proc_in_flight)

            fn, args, kwargs = calls[0]
            tab._on_processing_result(fn(*args, **kwargs))
            self.assertFalse(tab._proc_in_flight)

            tab._next_proc_t = 0.0
            tab.on_data(_chunk(rng, 4000, spikes=(1000,)))
            self.assertEqual(len(calls), 2)
            fn, args, kwargs = calls[1]
            tab._on_processing_result(fn(*args, **kwargs))

            cache = tab._spike_times_cache.get(0, [])
            hist_sum = int(tab._hist_states[0]['counts'].sum())
            self.assertEqual(hist_sum, len(cache))
            self.assertGreater(len(cache), 0)
        finally:
            tab.shutdown()
            tab.deleteLater()

    def test_intan_stale_session_result_dropped(self):
        from leech.device.intan_rhx.tab import IntanDeviceTab

        tab = IntanDeviceTab(sample_rate=20000.0, num_channels=1)
        try:
            tab._proc_in_flight = True
            tab.clear()
            self.assertFalse(tab._proc_in_flight)
            result = type('R', (), {'session_id': 0, 'selected_ch': 0})()
            tab._on_processing_result(result)
            self.assertNotIn(0, tab._channel_results)
        finally:
            tab.shutdown()
            tab.deleteLater()

    def test_intan_raw_renders_on_every_host_tick(self):
        import time
        from types import SimpleNamespace
        from leech.device.intan_rhx.tab import IntanDeviceTab

        tab = IntanDeviceTab(sample_rate=20000.0, num_channels=1)
        try:
            tab._proc_worker.schedule = lambda *a, **k: None
            rng = np.random.default_rng(5)
            tab.on_data(_chunk(rng, 400))
            self.assertTrue(tab._render_requested)
            tab._render_requested = False

            tab._last_raw_render_t = time.perf_counter()
            tab.render()
            tab._last_raw_render_t = time.perf_counter()
            tab.render()
            self.assertEqual(tab._tel_raw_renders, 2)

            tab._render_requested = False
            tab._on_processing_result(SimpleNamespace(
                session_id=tab._session_id,
                selected_ch=0,
                has_psd_update=True,
                psd_f=np.array([1.0]),
            ))
            self.assertTrue(tab._psd_pending)
            self.assertTrue(tab._render_requested)
        finally:
            tab.shutdown()
            tab.deleteLater()

    def test_host_timer_uses_precise_timer(self):
        from PyQt5 import QtCore
        from leech.gui.tabs.host import TabHost

        host = TabHost()
        try:
            self.assertEqual(host.render_timer.timerType(), QtCore.Qt.PreciseTimer)
        finally:
            host.deleteLater()

    def test_host_renders_active_tab_every_tick_and_defers_hidden(self):
        from leech.gui.tabs.base import DataTab
        from leech.gui.tabs.host import TabHost

        class DummyTab(DataTab):
            def __init__(self, sample_rate=1.0, num_channels=1,
                         channel_labels=None, parent=None):
                super().__init__(parent=parent)
                self.renders = 0

            def on_data(self, chunk):
                self._render_requested = True

            def render(self):
                self.renders += 1
                self._render_requested = False

            def shutdown(self):
                return True

        host = TabHost()
        try:
            host.add_tab("A", DummyTab, 1.0)
            host.add_tab("B", DummyTab, 1.0)
            tab_a, tab_b = host._tabs["A"], host._tabs["B"]
            host.set_receiving_state(True)
            host.on_data("A", np.zeros((1, 4), dtype=np.float32))
            host._render_all()
            self.assertEqual(tab_a.renders, 1)
            self.assertEqual(tab_b.renders, 0)
            # No new chunk, but active receiving tab renders on every host tick.
            host._render_all()
            self.assertEqual(tab_a.renders, 2)

            host.tab_widget.setCurrentWidget(tab_b)
            host.on_data("B", np.zeros((1, 4), dtype=np.float32))
            host._render_all()
            self.assertEqual(tab_b.renders, 1)
            host._render_all()
            self.assertEqual(tab_a.renders, 2)
            self.assertEqual(tab_b.renders, 2)
        finally:
            host.shutdown_workers()
            host.deleteLater()

    def test_mea_renders_on_every_host_tick(self):
        from leech.device.mcs_mea.tab import McsMeaTab

        tab = McsMeaTab(sample_rate=20000.0, num_channels=2)
        try:
            tab.render()
            tab.render()
            self.assertEqual(tab._tel_render_calls, 2)
        finally:
            tab.shutdown()
            tab.deleteLater()

    def test_smu_plot_shows_raw_values_no_garbage(self):
        from leech.device.minismu.tab import SmuDeviceTab, _si_scale

        tab = SmuDeviceTab(sample_rate=10.0)
        try:
            v = 1.0 + 0.5 * np.sin(np.arange(30) / 5.0)
            i = 1e-3 * np.linspace(0.0, 2.0, 30)
            tab.on_data(np.vstack([v, i]).astype(np.float64))
            tab.render()
            xd, yd = tab.canvas.voltage_curve.getData()
            self.assertTrue(np.all(np.isfinite(yd)))
            base, _ = _si_scale(float(np.max(np.abs(v))))
            self.assertAlmostEqual(float(np.max(yd)) * base, float(np.max(v)), places=5)

            tab.on_device_configured(2, ['CH1', 'CH2'], 100.0)
            self.assertEqual(tab._ring.sample_rate, 100.0)
            self.assertFalse(hasattr(tab, '_model'))
        finally:
            tab.deleteLater()


if __name__ == "__main__":
    unittest.main()
