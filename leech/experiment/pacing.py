"""Shared polling policy for streaming acquisition loops."""

BUFFERED_POLL_INTERVAL_S = 0.02


def stream_poll_delay(device, n_samp, sample_rate, elapsed):
    """Seconds to sleep after one read_data() call.

    Buffered devices acquire independently of polling, so poll on a fixed
    wall-clock cadence and never let read overhead grow the next chunk.
    On-demand devices produce one sample per read; keep sample-rate pacing
    so an unpaced poll cannot dilute their sample-count timeline.
    """
    if getattr(device, "buffered_acquisition", False):
        return max(0.0, BUFFERED_POLL_INTERVAL_S - elapsed)
    if n_samp > 0 and sample_rate > 0:
        return max(n_samp / float(sample_rate) - elapsed, 0.001)
    return 0.01
