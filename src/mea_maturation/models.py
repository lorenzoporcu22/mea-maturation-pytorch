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
