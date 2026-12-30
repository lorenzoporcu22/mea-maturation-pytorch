"""Cross-validation by well and by recording day."""

import numpy as np
import torch

from .training import predict_recordings, standardize, train, train_on_windows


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


def evaluate_windows(make_model, windows, y, splits, n_seeds=3, device="cpu"):
    """Same as evaluate, for recordings cut into windows of activity over time."""
    windows, y = windows.to(device), y.to(device)
    errors = torch.full((n_seeds, len(y)), float("nan"))
    for split in splits:
        is_train, is_val, is_test = (mask.to(device) for mask in split)
        # One mean and one standard deviation per channel, from training data only.
        mean = windows[is_train].mean(dim=(0, 1, 3), keepdim=True)
        std = windows[is_train].std(dim=(0, 1, 3), keepdim=True)
        x_scaled = (windows - mean) / std
        y_mean, y_std = y[is_train].mean(), y[is_train].std()
        y_scaled = (y - y_mean) / y_std
        for seed in range(n_seeds):
            torch.manual_seed(seed)
            model = make_model().to(device)
            train_on_windows(model, x_scaled, y_scaled, is_train, is_val)
            with torch.no_grad():
                prediction = predict_recordings(model, x_scaled[is_test])
            prediction = prediction * y_std + y_mean
            error = (prediction - y[is_test].squeeze(1)).abs()
            errors[seed, split[2]] = error.cpu()
    return errors.mean(dim=0).numpy()


def mean_age_errors(y, splits):
    """Errors of a baseline that always answers the mean age of the training data."""
    errors = torch.full((len(y),), float("nan"))
    for is_train, _, is_test in splits:
        errors[is_test] = (y[is_test] - y[is_train].mean()).abs().squeeze(1)
    return errors.numpy()


def splits_for_test(plates, wells, train_plate="MEA1"):
    """Train on one plate and test on all the others.

    Each well of the training plate is used once for early stopping. The plate must
    be checked too, because different plates use the same well names.
    """
    is_test = torch.tensor(plates != train_plate)
    for name in sorted(set(wells[plates == train_plate])):
        is_val = torch.tensor((plates == train_plate) & (wells == name))
        yield ~(is_test | is_val), is_val, is_test
