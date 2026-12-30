import numpy as np
import torch
from torch import nn

from mea_maturation.evaluation import (
    evaluate,
    evaluate_windows,
    splits_by_day,
    splits_by_well,
    splits_for_test,
)
from mea_maturation.models import CNN
from mea_maturation.training import predict_recordings, standardize, train

WELLS = np.repeat(["A3", "A4", "B3"], 19)
DIVS = np.tile(np.arange(19), 3)


def check_splits(splits, groups):
    tested = torch.zeros(len(groups), dtype=torch.int)
    for is_train, is_val, is_test in splits:
        assert torch.equal(is_train.int() + is_val.int() + is_test.int(), torch.ones(57, dtype=torch.int))
        roles = [set(groups[mask.numpy()]) for mask in (is_train, is_val, is_test)]
        assert not (roles[0] & roles[1] or roles[0] & roles[2] or roles[1] & roles[2])
        tested += is_test
    assert (tested == 1).all()  # every recording is tested exactly once


def test_wells_and_days_never_mix_between_groups():
    check_splits(splits_by_well(WELLS), WELLS)
    check_splits(splits_by_day(DIVS), DIVS)


def test_scaling_ignores_data_outside_training():
    x, y = torch.randn(20, 2), torch.randn(20, 1)
    is_train = torch.arange(20) < 10
    before = standardize(x, y, is_train)
    x[15], y[15] = 1000.0, 1000.0
    after = standardize(x, y, is_train)
    assert torch.equal(before[0][:10], after[0][:10])
    assert before[2:] == after[2:]


def test_early_stopping_restores_the_best_weights():
    # Validation follows the opposite rule, so training soon makes it worse.
    torch.manual_seed(0)
    x = torch.randn(40, 1)
    is_train = torch.arange(40) < 30
    y = torch.where(is_train[:, None], x, -x)
    model = nn.Linear(1, 1)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    epochs = train(model, x, y, is_train, ~is_train, patience=5)
    assert epochs < 20
    assert model.weight.item() < 0.3  # full training would reach 1


def test_evaluate_recovers_a_simple_rule():
    x = torch.randn(57, 2, generator=torch.Generator().manual_seed(0))
    y = 30 + 10 * x[:, :1]
    errors = evaluate(lambda: nn.Linear(2, 1), x, y, splits_by_well(WELLS), n_seeds=1)
    assert errors.shape == (57,)
    assert errors.mean() < 0.5


def test_window_predictions_are_averaged_within_each_recording():
    def first_value(x):
        return x[:, 0, :1]

    windows = torch.zeros(2, 10, 2, 5)
    windows[0, :, 0, 0] = 3.0
    windows[1, :, 0, 0] = torch.arange(10.0)
    assert predict_recordings(first_value, windows).tolist() == [3.0, 4.5]


def test_evaluate_windows_learns_from_signal_level():
    generator = torch.Generator().manual_seed(0)
    level = torch.randn(57, generator=generator)
    noise = 0.1 * torch.randn(57, 4, 2, 40, generator=generator)
    windows = level.view(-1, 1, 1, 1) + noise
    y = (30 + 10 * level).view(-1, 1)
    errors = evaluate_windows(CNN, windows, y, splits_by_well(WELLS), n_seeds=1)
    assert errors.shape == (57,)
    assert errors.mean() < 3  # always answering the mean gives about 8


def test_test_plates_are_never_used_for_training():
    plates = np.repeat(["MEA1", "MEA2"], 57)
    wells = np.tile(WELLS, 2)  # both plates use the same well names
    splits = list(splits_for_test(plates, wells))
    assert len(splits) == 3
    for is_train, is_val, is_test in splits:
        assert set(plates[is_train.numpy()]) == set(plates[is_val.numpy()]) == {"MEA1"}
        assert (is_train.sum(), is_val.sum(), is_test.sum()) == (38, 19, 57)
        assert not (is_train & is_val).any()
