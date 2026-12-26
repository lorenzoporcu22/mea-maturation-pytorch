"""Reproduce the cross-validation results and the figure in the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from mea_maturation.evaluation import (
    evaluate,
    evaluate_windows,
    mean_age_errors,
    splits_by_day,
    splits_by_well,
)
from mea_maturation.features import FEATURES, feature_table
from mea_maturation.models import CNN, MLP
from mea_maturation.signals import window_table

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "error_by_age.png"


def main():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    table = feature_table("MEA1")
    windows, recordings = window_table("MEA1")
    if not table[["well", "div"]].equals(recordings[["well", "div"]]):
        raise ValueError("Features and windows are not in the same order")

    x = torch.tensor(table[FEATURES].to_numpy(), dtype=torch.float32)
    y = torch.tensor(table[["div"]].to_numpy(), dtype=torch.float32)
    windows = torch.tensor(windows)
    wells, divs = table["well"].to_numpy(), table["div"].to_numpy()

    models = {
        "Mean age": lambda splits: mean_age_errors(y, splits),
        "Linear": lambda splits: evaluate(
            lambda: nn.Linear(len(FEATURES), 1), x, y, splits
        ),
        "MLP": lambda splits: evaluate(lambda: MLP(len(FEATURES)), x, y, splits),
        "CNN": lambda splits: evaluate_windows(CNN, windows, y, splits, device=device),
    }
    results = {
        name: (run(splits_by_well(wells)), run(splits_by_day(divs)))
        for name, run in models.items()
    }

    print("Mean absolute error (days)")
    print(f"{'model':10s} {'unseen well':>12s} {'unseen day':>12s}")
    for name, (by_well, by_day) in results.items():
        print(f"{name:10s} {by_well.mean():12.1f} {by_day.mean():12.1f}")

    days = sorted(set(divs))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for k, (ax, title) in enumerate(zip(axes, ("Unseen well", "Unseen day"))):
        for name in ("MLP", "CNN"):
            errors = results[name][k]
            means = [errors[divs == day].mean() for day in days]
            ax.plot(days, means, "o-", label=name)
        ax.set_title(title)
        ax.set_xlabel("True age (DIV)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(bottom=0)  # after plotting both panels, which share this axis
    axes[0].set_ylabel("Mean absolute error (days)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    main()
