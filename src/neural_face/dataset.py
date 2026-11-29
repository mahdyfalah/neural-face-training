import torch
from torch.utils.data import Dataset


class DummyDataset(Dataset):
    """Random data so the training loop runs before real data exists. Replace with real loading."""

    def __init__(self, size: int = 1024, in_features: int = 9):
        self.x = torch.randn(size, in_features)
        self.y = torch.rand(size, 3)

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, i: int):
        return self.x[i], self.y[i]
