import torch
from torch.utils.data import DataLoader

from mea_maturation.models import CNN, MLP, CultureDataset


def test_dataset_returns_matching_pairs():
    x = torch.arange(12.0).reshape(4, 3)
    y = torch.arange(4.0).reshape(4, 1)
    data = CultureDataset(x, y)
    assert len(data) == 4
    features, age = data[2]
    assert torch.equal(features, x[2]) and torch.equal(age, y[2])


def test_mlp_gives_one_prediction_per_recording():
    data = CultureDataset(torch.randn(10, 6), torch.randn(10, 1))
    x_batch, y_batch = next(iter(DataLoader(data, batch_size=4)))
    assert MLP(6)(x_batch).shape == y_batch.shape == (4, 1)


def test_mlp_is_not_linear():
    torch.manual_seed(0)
    model = MLP(1)
    with torch.no_grad():
        left, middle, right = model(torch.tensor([[-5.0], [0.0], [5.0]])).flatten()
    assert not torch.isclose((left + right) / 2, middle)


def test_cnn_gives_one_prediction_per_window():
    assert CNN()(torch.randn(5, 2, 120)).shape == (5, 1)
