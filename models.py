"""
Model Architectures for Loss Landscape Analysis.
Includes:
- SimpleMLP / DeepMLP with optional Skip Connections (ResNet-style) and BatchNorm
- SimpleCNN for 2D image/feature classification
"""

import torch
import torch.nn as nn


class ResBlock(nn.Module):
    def __init__(self, hidden_dim: int, use_batchnorm: bool = True):
        super().__init__()
        self.use_batchnorm = use_batchnorm
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.bn1 = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.Identity()
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.bn2 = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = self.relu(self.bn1(self.fc1(x)))
        out = self.bn2(self.fc2(out))
        out = self.relu(out + residual)
        return out


class DeepMLP(nn.Module):
    """
    Multi-layer Perceptron with configurable depth, skip connections, and batch normalization.
    Allows studying the effect of architectural features on the sharpness/smoothness of the loss landscape.
    """
    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 64,
        num_layers: int = 4,
        num_classes: int = 2,
        use_skip: bool = False,
        use_batchnorm: bool = False,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.use_skip = use_skip
        self.use_batchnorm = use_batchnorm

        self.input_layer = nn.Linear(input_dim, hidden_dim)
        self.input_bn = nn.BatchNorm1d(hidden_dim) if use_batchnorm else nn.Identity()
        self.relu = nn.ReLU()

        if use_skip:
            self.blocks = nn.ModuleList([
                ResBlock(hidden_dim, use_batchnorm=use_batchnorm)
                for _ in range(num_layers // 2)
            ])
        else:
            layers = []
            for _ in range(num_layers - 1):
                layers.append(nn.Linear(hidden_dim, hidden_dim))
                if use_batchnorm:
                    layers.append(nn.BatchNorm1d(hidden_dim))
                layers.append(nn.ReLU())
            self.blocks = nn.Sequential(*layers)

        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.input_bn(self.input_layer(x)))
        if self.use_skip:
            for block in self.blocks:
                out = block(out)
        else:
            out = self.blocks(out)
        out = self.classifier(out)
        return out


class SimpleCNN(nn.Module):
    """
    Convolutional Neural Network for image classification (e.g. MNIST / FashionMNIST).
    """
    def __init__(self, num_classes: int = 10, use_batchnorm: bool = True):
        super().__init__()
        self.use_batchnorm = use_batchnorm

        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16) if use_batchnorm else nn.Identity()
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32) if use_batchnorm else nn.Identity()
        self.pool = nn.MaxPool2d(2, 2)
        self.relu = nn.ReLU()
        self.fc1 = nn.Linear(32 * 7 * 7, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input shape: (B, 1, 28, 28)
        x = self.pool(self.relu(self.bn1(self.conv1(x))))  # -> (B, 16, 14, 14)
        x = self.pool(self.relu(self.bn2(self.conv2(x))))  # -> (B, 32, 7, 7)
        x = x.view(x.size(0), -1)                          # -> (B, 32*7*7)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x
