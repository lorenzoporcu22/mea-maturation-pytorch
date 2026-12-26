"""Load the hPSC spike files and turn them into (electrode x time) arrays."""

import re
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
DURATION_S = 600.0
# Axion 12-well plate: 64 electrodes per well, named by column and row (11 ... 88).
ELECTRODES = [f"{i}{j}" for i in range(1, 9) for j in range(1, 9)]


def list_recordings(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Return one row per (plate, well, DIV), using only wells that were plated."""
    data_dir = Path(data_dir)
    rows = []
    for log_path in sorted(data_dir.glob("*_expLog.csv")):
        log = pd.read_csv(log_path)
        plate = log["Plate.SN"].iloc[0]
        wells = log.loc[log["Treatment"] != "ExcludedWell", "Well"]
        for path in data_dir.glob(f"*_{plate}_DIV*_spikes.csv"):
            div = int(re.search(r"_DIV(\d+)_", path.name).group(1))
            rows += [{"plate": plate, "well": well, "div": div} for well in wells]
    if not rows:
        raise FileNotFoundError(
            f"No recordings in {data_dir}. Run scripts/download_data.py first."
        )
    return pd.DataFrame(rows).sort_values(["plate", "well", "div"], ignore_index=True)


def noisy_electrodes(plate: str, div: int, data_dir: Path = DATA_DIR) -> set[str]:
    """Channels the dataset authors marked as noisy, e.g. {"C4_77"}."""
    path = Path(data_dir) / f"noisy_electrodes_hPSC_{plate}.csv"
    table = pd.read_csv(path, dtype=str)  # str: a day may have no noisy electrodes
    return set(table[f"DIV{div}"].dropna().str.strip()) - {""}


def load_spikes(plate: str, div: int, data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """Load one plate recording with columns well, electrode, time (seconds).

    Noisy electrodes are removed. So are exact duplicates: the same electrode
    cannot fire twice at the same sample.
    """
    (path,) = Path(data_dir).glob(f"*_{plate}_DIV{div}_spikes.csv")
    spikes = pd.read_csv(path).drop_duplicates()
    spikes = spikes[~spikes["Channel"].isin(noisy_electrodes(plate, div, data_dir))]
    parts = spikes["Channel"].str.split("_", expand=True)
    return pd.DataFrame(
        {"well": parts[0], "electrode": parts[1], "time": spikes["Time"]}
    ).reset_index(drop=True)


def bin_spikes(
    spikes: pd.DataFrame, well: str, bin_s: float = 0.1, duration_s: float = DURATION_S
) -> np.ndarray:
    """Count spikes per electrode and time bin for one well.

    Returns a float32 array of shape (64, n_bins), rows ordered as ELECTRODES.
    Silent and removed electrodes are both rows of zeros.
    """
    n_bins = int(round(duration_s / bin_s))
    selected = spikes[spikes["well"] == well]
    row = pd.Index(ELECTRODES).get_indexer(selected["electrode"])
    if (row < 0).any():
        raise ValueError("Unknown electrode name")
    # A spike at exactly t = duration belongs to the last bin.
    column = np.minimum((selected["time"].to_numpy() / bin_s).astype(int), n_bins - 1)
    counts = np.zeros((len(ELECTRODES), n_bins), dtype=np.float32)
    np.add.at(counts, (row, column), 1)
    return counts
