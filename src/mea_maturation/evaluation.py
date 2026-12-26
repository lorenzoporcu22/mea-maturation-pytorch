"""Cross-validation by well and by recording day."""

import numpy as np
import torch

from .training import standardize, train


def splits_by_well(wells):
    """Each well is the test set once; the next well is used for early stopping."""
    names = sorted(set(wells))
    for i, name in enumerate(names):
        is_test = torch.tensor(wells == name)
        is_val = torch.tensor(wells == names[(i + 1) % len(names)])
        yield ~(is_test | is_val), is_val, is_test


def splits_by_day(divs):
    """Each day is the test set once; three other days are used for early stopping."""
    days = sorted(set(divs))
    for i, day in enumerate(days):
        val_days = [days[(i + step) % len(days)] for step in (4, 9, 14)]
        is_test = torch.tensor(divs == day)
        is_val = torch.tensor(np.isin(divs, val_days))
        yield ~(is_test | is_val), is_val, is_test


def evaluate(make_model, x, y, splits, n_seeds=3):
    """Absolute error in days for every recording, predicted while in the test set."""
    errors = torch.full((n_seeds, len(y)), float("nan"))
    for is_train, is_val, is_test in splits:
        x_scaled, y_scaled, y_mean, y_std = standardize(x, y, is_train)
        for seed in range(n_seeds):
            torch.manual_seed(seed)
            model = make_model()
            train(model, x_scaled, y_scaled, is_train, is_val)
            with torch.no_grad():
                prediction = model(x_scaled[is_test]) * y_std + y_mean
            errors[seed, is_test] = (prediction - y[is_test]).abs().squeeze(1)
    return errors.mean(dim=0).numpy()


def mean_age_errors(y, splits):
    """Errors of a baseline that always answers the mean age of the training data."""
    errors = torch.full((len(y),), float("nan"))
    for is_train, _, is_test in splits:
        errors[is_test] = (y[is_test] - y[is_train].mean()).abs().squeeze(1)
    return errors.numpy()
