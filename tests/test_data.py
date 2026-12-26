import numpy as np
import pandas as pd
import pytest

from mea_maturation.data import ELECTRODES, bin_spikes, list_recordings, load_spikes


@pytest.fixture
def data_dir(tmp_path):
    """A miniature plate with one plated well, one noisy channel, one duplicate."""
    (tmp_path / "hPSC_1_MEA9_DIV3_expLog.csv").write_text(
        "Plate.SN,Well,Treatment\nMEA9,A1,ExcludedWell\nMEA9,B3,NoTreatment\n"
    )
    (tmp_path / "noisy_electrodes_hPSC_MEA9.csv").write_text("DIV3,DIV7\n B3_12 ,\n")
    for div in (3, 7):
        (tmp_path / f"hPSC_1_MEA9_DIV{div}_spikes.csv").write_text(
            "Channel,Time\nB3_11,0.05\nB3_11,0.05\nB3_12,0.2\nB3_88,1.0\n"
        )
    return tmp_path


def test_only_plated_wells_are_listed(data_dir):
    recordings = list_recordings(data_dir)
    assert recordings["well"].unique().tolist() == ["B3"]
    assert recordings["div"].tolist() == [3, 7]


def test_missing_data_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        list_recordings(tmp_path)


def test_duplicates_and_noisy_electrodes_are_removed(data_dir):
    assert load_spikes("MEA9", 3, data_dir)["electrode"].tolist() == ["11", "88"]


def test_noisy_electrodes_are_specific_to_the_day(data_dir):
    assert "12" in load_spikes("MEA9", 7, data_dir)["electrode"].tolist()


def test_binning_places_spikes_correctly():
    spikes = pd.DataFrame(
        {
            "well": ["B3", "B3", "B3", "C4"],
            "electrode": ["11", "11", "88", "11"],
            "time": [0.05, 0.07, 1.0, 0.05],
        }
    )
    counts = bin_spikes(spikes, "B3", bin_s=0.1, duration_s=1.0)
    assert counts.shape == (64, 10)
    assert counts.dtype == np.float32
    assert counts[ELECTRODES.index("11"), 0] == 2
    assert counts[ELECTRODES.index("88"), -1] == 1  # spike exactly at the end
    assert counts.sum() == 3  # the C4 spike is not included
