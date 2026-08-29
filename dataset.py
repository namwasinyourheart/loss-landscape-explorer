"""
Dataset generation for CPU-friendly loss landscape experiments.
Generates non-linear 2D classification problems (Moons, Spirals, Circles)
that train in seconds on CPU while exhibiting rich loss landscape dynamics.
"""

import numpy as np
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import make_moons, make_circles


def get_dataset(name: str = "moons", n_samples: int = 1000, noise: float = 0.15, random_state: int = 42):
    """
    Generate synthetic 2D classification datasets.
    Returns:
        X_train, y_train, X_test, y_test as torch.Tensor
    """
    np.random.seed(random_state)
    torch.manual_seed(random_state)

    if name == "moons":
        X, y = make_moons(n_samples=n_samples, noise=noise, random_state=random_state)
    elif name == "circles":
        X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=random_state)
    elif name == "spiral":
        # Two-spiral dataset
        n = n_samples // 2
        theta = np.sqrt(np.random.rand(n)) * 2 * np.pi
        r_a = 2 * theta + np.pi
        data_a = np.array([np.cos(theta) * r_a, np.sin(theta) * r_a]).T + np.random.randn(n, 2) * noise * 2
        r_b = -2 * theta - np.pi
        data_b = np.array([np.cos(theta) * r_b, np.sin(theta) * r_b]).T + np.random.randn(n, 2) * noise * 2
        X = np.vstack([data_a, data_b])
        y = np.hstack([np.zeros(n, dtype=np.int64), np.ones(n, dtype=np.int64)])
        # Standardize
        X = (X - X.mean(axis=0)) / X.std(axis=0)
    else:
        raise ValueError(f"Unknown dataset name: {name}")

    # Split train/test (80/20)
    split_idx = int(0.8 * n_samples)
    indices = np.random.permutation(n_samples)
    train_idx, test_idx = indices[:split_idx], indices[split_idx:]

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.long)
    X_test = torch.tensor(X[test_idx], dtype=torch.float32)
    y_test = torch.tensor(y[test_idx], dtype=torch.long)

    return X_train, y_train, X_test, y_test


def get_dataloaders(X_train, y_train, X_test, y_test, batch_size: int = 64):
    train_ds = TensorDataset(X_train, y_train)
    test_ds = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
