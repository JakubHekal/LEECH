import os
import time
import unittest

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QLabel, QSplitter

from leech import __version__
from leech.plot_settings import _SETTINGS, load_list, save_list
from leech.screens.stage import FluentExpander, MainStage
from leech.gui.tabs.host import TabHost
from leech.screens.timeline import ExperimentTimeline


def _spin(seconds=0.4):
    app = QApplication.instance()
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


class StageLayoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_version_bumped(self):
        self.assertEqual(__version__, "1.6.0")

    def test_main_stage_uses_splitter(self):
        stage = MainStage()
        self.assertEqual(len(stage.findChildren(QSplitter)), 2)
        h = stage._h_splitter
        self.assertEqual(h.orientation(), Qt.Horizontal)
        self.assertEqual(h.count(), 3)
        for i in range(3):
            self.assertFalse(h.isCollapsible(i))

    def test_vertical_splitter_between_plot_and_timeline(self):
        stage = MainStage()
        v = stage._v_splitter
        self.assertEqual(v.count(), 2)
        self.assertIsInstance(v.widget(0), TabHost)
        self.assertIsInstance(v.widget(1), ExperimentTimeline)
        for i in range(2):
            self.assertFalse(v.isCollapsible(i))

    def test_splitter_sizes_roundtrip(self):
        key = "layout/test_sizes"
        old = _SETTINGS.value(key)
        try:
            save_list(key, [111, 222, 333])
            self.assertEqual(load_list(key, [1, 2]), [111, 222, 333])
            _SETTINGS.setValue(key, "garbage")
            self.assertEqual(load_list(key, [9, 9]), [9, 9])
            _SETTINGS.remove(key)
            self.assertEqual(load_list(key, [7, 7]), [7, 7])
        finally:
            if old is None:
                _SETTINGS.remove(key)
            else:
                _SETTINGS.setValue(key, old)

    def test_intan_raw_view_follows_past_buffer(self):
        from leech.device.intan_rhx.tab import IntanDeviceTab

        tab = IntanDeviceTab(sample_rate=1000.0, num_channels=1)
        try:
            n = 310000
            t = np.arange(n, dtype=np.float64) / 1000.0
            y = (np.sin(2 * np.pi * 5 * t) * 100.0).astype(np.float32).reshape(1, -1)
            tab._ring.write(t, y)
            tab._model.append_from_ring(tab._ring)
            tab.sample_counter = n
            tab.render()
            self.assertGreater(tab.canvas.raw_plot.vb.viewRange()[0][1], 300.0)
        finally:
            tab.shutdown()
            tab.deleteLater()

    def test_expander_release_max_height(self):
        e = FluentExpander("t", expanded=True)
        e.setContentWidget(QLabel("hi"))
        e.resize(200, 100)
        e.show()
        e._toggle()
        _spin()
        self.assertFalse(e._content_frame.isVisible())
        e._toggle()
        _spin()
        self.assertTrue(e._content_frame.isVisible())
        self.assertEqual(e._content_frame.maximumHeight(), 16777215)


if __name__ == "__main__":
    unittest.main()
