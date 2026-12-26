"""Training loop with early stopping."""

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader

from .models import CultureDataset


def standardize(x, y, is_train):
    """Scale features and ages using the mean and std of the training data only."""
    x_scaled = (x - x[is_train].mean(dim=0)) / x[is_train].std(dim=0)
    y_mean, y_std = y[is_train].mean(), y[is_train].std()
    return x_scaled, (y - y_mean) / y_std, y_mean, y_std


def train(
    model, x, y, is_train, is_val, max_epochs=300, patience=30, learning_rate=0.01
):
    """Train until the validation error stops improving, then restore the best weights.

    Returns the number of epochs that were run.
    """
    loader = DataLoader(
        CultureDataset(x[is_train], y[is_train]), batch_size=16, shuffle=True
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_error = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    counter = 0

    for epoch in range(max_epochs):
        model.train()
        for x_batch, y_batch in loader:
            loss = loss_fn(model(x_batch), y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_error = (model(x[is_val]) - y[is_val]).abs().mean().item()

        if val_error < best_error:
            best_error = val_error
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_weights)
    return epoch + 1


def predict_recordings(model, windows):
    """Predict one value per recording: the mean over its windows.

    windows has shape (recordings, windows, channels, time).
    """
    predictions = model(windows.flatten(0, 1))
    return predictions.view(len(windows), -1).mean(dim=1)


def train_on_windows(
    model, x, y, is_train, is_val, max_epochs=60, patience=10, learning_rate=0.003
):
    """Like train, for recordings cut into windows. Every window gets the age of
    its recording, but early stopping looks at whole recordings.
    """
    x_train = x[is_train].flatten(0, 1)
    y_train = y[is_train].repeat_interleave(x.shape[1], dim=0)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    loss_fn = nn.MSELoss()

    best_error = float("inf")
    best_weights = copy.deepcopy(model.state_dict())
    counter = 0

    for epoch in range(max_epochs):
        # The data are already in GPU memory, so batches are taken directly.
        for batch in torch.randperm(len(x_train)).to(x.device).split(32):
            loss = loss_fn(model(x_train[batch]), y_train[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            predictions = predict_recordings(model, x[is_val])
            val_error = (predictions - y[is_val].squeeze(1)).abs().mean().item()

        if val_error < best_error:
            best_error = val_error
            best_weights = copy.deepcopy(model.state_dict())
            counter = 0
        else:
            counter += 1
            if counter >= patience:
                break

    model.load_state_dict(best_weights)
    return epoch + 1
