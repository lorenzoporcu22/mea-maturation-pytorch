"""Network activity over time, used as input for the convolutional network."""

import numpy as np
import pandas as pd

from .data import bin_spikes, list_recordings, load_spikes

BIN_S = 0.5
WINDOW_S = 60.0


def activity_windows(
    counts: np.ndarray, bin_s: float = BIN_S, window_s: float = WINDOW_S
) -> np.ndarray:
    """Cut one recording into windows of network activity.

    Returns shape (n_windows, 2, n_bins). The channels are the log of the total
    spike count and the share of electrodes that fired. Neither depends on the
    order of the electrodes, which has no meaning across wells.
    """
    signal = np.stack([np.log1p(counts.sum(axis=0)), (counts > 0).mean(axis=0)])
    bins_per_window = int(round(window_s / bin_s))
    n_windows = signal.shape[1] // bins_per_window
    signal = signal[:, : n_windows * bins_per_window]
    windows = signal.reshape(2, n_windows, bins_per_window).transpose(1, 0, 2)
    return windows.astype(np.float32)


def window_table(plate: str) -> tuple[np.ndarray, pd.DataFrame]:
    """Windows of every recording of a plate, and the matching (well, DIV) rows."""
    recordings = list_recordings().query("plate == @plate").reset_index(drop=True)
    windows = [None] * len(recordings)
    for div, group in recordings.groupby("div"):
        spikes = load_spikes(plate, div)
        for i, well in group["well"].items():
            windows[i] = activity_windows(bin_spikes(spikes, well, bin_s=BIN_S))
    return np.stack(windows), recordings
