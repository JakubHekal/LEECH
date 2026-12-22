import unittest

import numpy as np

from leech.device.intan_rhx._processing_tasks import _run_all_channels


def _golden_run(fs=20000.0, n_ch=128):
    rng = np.random.default_rng(20261119)
    n = 24000
    t = np.arange(n, dtype=np.float64) / fs
    y = rng.standard_normal((n_ch, n)).astype(np.float64) * 8.0
    for k in range(n_ch):
        for p in (1000 + 37 * k, 7000 + 53 * k, 14000 + 41 * k,
                  19000 + 71 * k):
            if p + 30 < n:
                y[k, p:p + 20] += 400.0 * (1 if k % 2 == 0 else -1)

    last_scans = {}
    hist_states = {}
    caches = {}
    results = []
    for start in (0, 8000, 16000):
        stop = min(n, start + 8000)
        res = _run_all_channels(
            y[:, start:stop], t[start:stop], fs, 17,
            caches, last_scans, False, True, hist_states,
            abs_start=start, spike_bin_sec=5.0,
        )
        caches = res.all_spike_caches
        last_scans = res.last_scans
        hist_states = res.hist_states
        results.append(res)
    return results


class SpikeParityTest(unittest.TestCase):
    """Pins current spike behaviour so the incremental rewrite must match exactly."""

    def test_golden_run_is_deterministic(self):
        a = _golden_run()
        b = _golden_run()
        for ra, rb in zip(a, b):
            self.assertEqual(ra.last_scans, rb.last_scans)
            self.assertEqual(ra.all_spike_caches, rb.all_spike_caches)
            for ch in ra.hist_states:
                np.testing.assert_array_equal(
                    ra.hist_states[ch]['counts'], rb.hist_states[ch]['counts']
                )

    def test_golden_counts_are_stable(self):
        # Negative-only detection: even channels carry +400 pulses (not
        # counted), odd channels carry -400 pulses (1 count per pulse).
        results = _golden_run()
        counts = [len(res.all_spike_caches[ch]) for res in results for ch in (0, 17, 127)]
        self.assertEqual(counts, [0, 2, 1, 0, 3, 2, 0, 4, 3])
        final_counts = results[-1].hist_states[17]['counts']
        self.assertEqual(int(final_counts.sum()), 4)

    def test_carried_filter_state_matches_golden(self):
        fs = 20000.0
        n = 24000
        rng = np.random.default_rng(20261119)
        t = np.arange(n, dtype=np.float64) / fs
        y = rng.standard_normal((128, n)).astype(np.float64) * 8.0
        for k in range(128):
            for p in (1000 + 37 * k, 7000 + 53 * k, 14000 + 41 * k,
                      19000 + 71 * k):
                if p + 30 < n:
                    y[k, p:p + 20] += 400.0 * (1 if k % 2 == 0 else -1)

        caches = {}
        last_scans = {}
        hist_states = {}
        state = None
        results = []
        for start in (0, 8000, 16000):
            stop = min(n, start + 8000)
            res = _run_all_channels(
                y[:, start:stop], t[start:stop], fs, 17,
                caches, last_scans, False, True, hist_states,
                abs_start=start, spike_bin_sec=5.0, filter_state=state,
            )
            caches = res.all_spike_caches
            last_scans = res.last_scans
            hist_states = res.hist_states
            state = res.filter_state
            results.append(res)

        counts = [len(res.all_spike_caches[ch]) for res in results for ch in (0, 17, 127)]
        self.assertEqual(counts, [0, 2, 1, 0, 3, 2, 0, 4, 3])
        self.assertEqual(state.length, 24000)
        self.assertLessEqual(state.length, state.cap)

    def test_waveform_uses_last_n_from_supplied_window(self):
        fs = 20000.0
        n = 40000
        t = np.arange(n, dtype=np.float64) / fs
        sig = np.zeros((1, n), dtype=np.float64)
        for p in (36600, 37000, 39000):
            sig[0, p:p + 5] = -500.0

        res = _run_all_channels(
            sig[:, -200:], t[-200:], fs, 0,
            {0: [t[36600], t[37000], t[39000]]}, {}, False, True, {},
            abs_start=n - 200, waveform_spike_count=2,
            wf_t=t, wf_signal=sig[0],
        )

        self.assertIsNotNone(res.wf_mu)
        self.assertIsNotNone(res.wf_traces)
        self.assertEqual(res.wf_traces.shape[0], 2)
        # Averaged waveform trough sits at 0 ms (realigned after filtfilt).
        self.assertLess(res.wf_mu.min(), 0.0)
        self.assertAlmostEqual(float(res.wf_t_ms[int(np.argmin(res.wf_mu))]), 0.0, delta=0.11)

    def test_hist_sum_matches_cache_and_rebin(self):
        # Incremental hist must always agree with the cache and with a
        # from-cache rebin (the live sums-inflation bug broke this).
        from leech.device.intan_rhx._processing_tasks import _run_spike_rebin

        results = _golden_run()
        for res in results:
            for ch in (0, 17, 127):
                cache = res.all_spike_caches.get(ch, [])
                hist_sum = int(res.hist_states[ch]['counts'].sum()) if ch in res.hist_states else 0
                self.assertEqual(hist_sum, len(cache))
                reb = _run_spike_rebin(cache, 5.0, float(res.hist_states[ch]['last_t']))
                self.assertEqual(int(reb['data']['counts'].sum()), len(cache))

    def test_negative_only_detection(self):
        fs = 20000.0
        n = 40000
        t = np.arange(n, dtype=np.float64) / fs
        x = np.arange(n, dtype=np.float64)
        rng = np.random.default_rng(7)
        for amp, expected in ((-150.0, 1), (150.0, 0)):
            sig = rng.standard_normal((1, n)) * 8.0
            sig[0] += amp * np.exp(-((x - 10000) ** 2) / (2 * 5.0 ** 2))
            res = _run_all_channels(
                sig, t, fs, 0, {}, {}, False, True, {}, abs_start=0, spike_bin_sec=5.0,
            )
            cache = res.all_spike_caches.get(0, [])
            self.assertEqual(len(cache), expected)
            if expected:
                self.assertLessEqual(abs(cache[0] * fs - 10000), 10)

    def test_filter_state_resets_after_gap(self):
        fs = 20000.0
        n = 24000
        rng = np.random.default_rng(1)
        t = np.arange(n, dtype=np.float64) / fs
        y = rng.standard_normal((128, n)).astype(np.float64) * 8.0

        res = _run_all_channels(
            y[:, :8000], t[:8000], fs, 0, {}, {}, False, True, {},
            abs_start=0, filter_state=None,
        )
        state = res.filter_state
        self.assertEqual(state.end_abs, 8000)

        # Skip 8000..16000: the stream worker dropped that data.
        res2 = _run_all_channels(
            y[:, 16000:], t[16000:], fs, 0,
            res.all_spike_caches, res.last_scans, False, True, res.hist_states,
            abs_start=16000, filter_state=state,
        )
        self.assertEqual(res2.filter_state.end_abs, 24000)
        self.assertEqual(res2.filter_state.length, 8000)


if __name__ == "__main__":
    unittest.main()
