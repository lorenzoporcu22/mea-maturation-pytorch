"""Final test: train on plate MEA1, test on plates MEA2 and MEA4.

The models and settings were chosen before this test and must not be tuned on it.
"""

import numpy as np
import pandas as pd
import torch
from torch import nn

from mea_maturation.evaluation import (
    evaluate,
    evaluate_windows,
    mean_age_errors,
    splits_by_well,
    splits_for_test,
)
from mea_maturation.features import FEATURES, feature_table
from mea_maturation.models import CNN, MLP
from mea_maturation.signals import window_table

PLATES = ["MEA1", "MEA2", "MEA4"]


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    table = pd.concat([feature_table(plate) for plate in PLATES], ignore_index=True)
    window_parts, recording_parts = zip(*[window_table(plate) for plate in PLATES])
    windows = torch.tensor(np.concatenate(window_parts))
    recordings = pd.concat(recording_parts, ignore_index=True)
    keys = ["plate", "well", "div"]
    if not table[keys].equals(recordings[keys]):
        raise ValueError("Features and windows are not in the same order")

    x = torch.tensor(table[FEATURES].to_numpy(), dtype=torch.float32)
    y = torch.tensor(table[["div"]].to_numpy(), dtype=torch.float32)
    plates, wells, divs = (table[key].to_numpy() for key in keys)

    models = {
        "Mean age": lambda split: mean_age_errors(y, [split]),
        "Linear": lambda split: evaluate(
            lambda: nn.Linear(len(FEATURES), 1), x, y, [split]
        ),
        "MLP": lambda split: evaluate(lambda: MLP(len(FEATURES)), x, y, [split]),
        "CNN": lambda split: evaluate_windows(CNN, windows, y, [split], device=device),
    }
    print("Mean absolute error (days)")
    print(f"{'model':10s} {'MEA2':>8s} {'MEA4':>8s}")
    for name, run in models.items():
        errors = np.mean([run(split) for split in splits_for_test(plates, wells)], axis=0)
        by_plate = [errors[plates == plate].mean() for plate in ("MEA2", "MEA4")]
        print(f"{name:10s} {by_plate[0]:8.1f} {by_plate[1]:8.1f}")

    # MEA4 has only three ages, so compare it with the same ages on MEA1.
    on_mea1 = plates == "MEA1"
    errors = evaluate(
        lambda: MLP(len(FEATURES)), x[on_mea1], y[on_mea1], splits_by_well(wells[on_mea1])
    )
    same_ages = np.isin(divs[on_mea1], divs[plates == "MEA4"])
    print(f"MLP in cross-validation on MEA1, same ages as MEA4: {errors[same_ages].mean():.1f}")


if __name__ == "__main__":
    main()
