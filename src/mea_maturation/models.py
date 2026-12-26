"""Dataset and network used to predict culture age from summary features."""

from torch import nn
from torch.utils.data import Dataset


class CultureDataset(Dataset):
    """Pairs of (features, age), one per recording."""

    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


class MLP(nn.Module):
    """One hidden layer with a ReLU: enough to learn curves, not only lines."""

    def __init__(self, n_features, n_hidden=32):
        super().__init__()
        self.hidden = nn.Linear(n_features, n_hidden)
        self.relu = nn.ReLU()
        self.output = nn.Linear(n_hidden, 1)

    def forward(self, x):
        x = self.hidden(x)
        x = self.relu(x)
        x = self.output(x)
        return x


class CNN(nn.Module):
    """Two convolutions over time, then the mean presence of each pattern.

    Input: (batch, 2 channels, time). Output: one age per window.
    """

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(2, 16, kernel_size=11, padding=5)
        self.pool = nn.MaxPool1d(4)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=11, padding=5)
        self.relu = nn.ReLU()
        self.output = nn.Linear(32, 1)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = x.mean(dim=2)
        return self.output(x)
