"""Reproduce the cross-validation results and the figure in the README."""

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from mea_maturation.evaluation import (
    evaluate,
    mean_age_errors,
    splits_by_day,
    splits_by_well,
)
from mea_maturation.features import FEATURES, feature_table
from mea_maturation.models import MLP

FIGURE = Path(__file__).resolve().parents[1] / "figures" / "error_by_age.png"


def main():
    table = feature_table("MEA1")
    x = torch.tensor(table[FEATURES].to_numpy(), dtype=torch.float32)
    y = torch.tensor(table[["div"]].to_numpy(), dtype=torch.float32)
    wells, divs = table["well"].to_numpy(), table["div"].to_numpy()

    def run(make_model):
        if make_model is None:
            return mean_age_errors(y, splits_by_well(wells)), mean_age_errors(
                y, splits_by_day(divs)
            )
        return evaluate(make_model, x, y, splits_by_well(wells)), evaluate(
            make_model, x, y, splits_by_day(divs)
        )

    models = {
        "Mean age": None,
        "Linear": lambda: nn.Linear(len(FEATURES), 1),
        "MLP": lambda: MLP(len(FEATURES)),
    }
    results = {name: run(make_model) for name, make_model in models.items()}

    print("Mean absolute error (days)")
    print(f"{'model':10s} {'unseen well':>12s} {'unseen day':>12s}")
    for name, (by_well, by_day) in results.items():
        print(f"{name:10s} {by_well.mean():12.1f} {by_day.mean():12.1f}")

    days = sorted(set(divs))
    fig, ax = plt.subplots(figsize=(7, 4))
    for errors, label in zip(results["MLP"], ("Unseen well", "Unseen day")):
        ax.plot(days, [errors[divs == day].mean() for day in days], "o-", label=label)
    ax.set_xlabel("True age (DIV)")
    ax.set_ylabel("Mean absolute error (days)")
    ax.set_ylim(bottom=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    FIGURE.parent.mkdir(exist_ok=True)
    fig.savefig(FIGURE, dpi=200)


if __name__ == "__main__":
    main()
