"""Summary features of one recording, computed from (electrode x time) counts."""

import numpy as np
import pandas as pd

from .data import bin_spikes, list_recordings, load_spikes

FEATURES = [
    "log_rate",
    "active_fraction",
    "rate_cv",
    "network_cv",
    "peak_share",
    "synchrony",
]
ACTIVE_HZ = 10 / 60  # same criterion as the dataset authors: 10 spikes per minute


def recording_features(counts: np.ndarray, bin_s: float = 0.1) -> dict[str, float]:
    """Describe how much, where and when a network fires.

    log_rate         log of the mean firing rate per electrode (Hz)
    active_fraction  share of electrodes above 10 spikes per minute
    rate_cv          how unevenly firing is spread across electrodes
    network_cv       variability over time of the summed network activity
    peak_share       share of all spikes falling in the busiest 10% of bins
    synchrony        mean correlation between pairs of active electrodes
    """
    rates = counts.mean(axis=1) / bin_s
    if rates.sum() == 0:
        raise ValueError("Recording contains no spikes")
    network = counts.sum(axis=0)
    busiest = np.sort(network)[::-1][: max(1, len(network) // 10)]
    active = counts[rates > ACTIVE_HZ]
    if len(active) > 1:
        correlation = np.corrcoef(active)
        synchrony = correlation[np.triu_indices(len(active), k=1)].mean()
    else:
        synchrony = 0.0
    return {
        "log_rate": float(np.log(rates.mean())),
        "active_fraction": float((rates > ACTIVE_HZ).mean()),
        "rate_cv": float(rates.std() / rates.mean()),
        "network_cv": float(network.std() / network.mean()),
        "peak_share": float(busiest.sum() / network.sum()),
        "synchrony": float(synchrony),
    }


def feature_table(plate: str) -> pd.DataFrame:
    """Features for every recording of one plate, one row per (well, DIV)."""
    recordings = list_recordings().query("plate == @plate")
    rows = []
    for div, group in recordings.groupby("div"):
        spikes = load_spikes(plate, div)
        for well in group["well"]:
            features = recording_features(bin_spikes(spikes, well))
            rows.append({"plate": plate, "well": well, "div": div, **features})
    return pd.DataFrame(rows).sort_values(["well", "div"], ignore_index=True)
