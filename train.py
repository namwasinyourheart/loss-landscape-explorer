"""
Training routines with checkpoint tracking along optimization trajectories.
"""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, List, Tuple


def train_model(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    optimizer_type: str = "adam",
    lr: float = 0.01,
    weight_decay: float = 1e-4,
    epochs: int = 100,
    batch_size: int = 64,
    checkpoint_epochs: List[int] = None,
) -> Tuple[nn.Module, Dict]:
    """
    Train a model and capture intermediate state checkpoints for landscape analysis.
    """
    criterion = nn.CrossEntropyLoss()

    if optimizer_type.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_type.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_type}")

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    if checkpoint_epochs is None:
        checkpoint_epochs = [0, epochs // 4, epochs // 2, epochs]

    checkpoints = {}
    history = {"train_loss": [], "test_loss": [], "test_acc": []}

    # Record initial model (Epoch 0)
    if 0 in checkpoint_epochs:
        checkpoints[0] = copy.deepcopy(model)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            out = model(batch_x)
            loss = criterion(out, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch_x.size(0)

        train_loss = total_loss / len(X_train)

        # Eval
        model.eval()
        with torch.no_grad():
            test_out = model(X_test)
            test_loss = criterion(test_out, y_test).item()
            preds = test_out.argmax(dim=-1)
            test_acc = (preds == y_test).float().mean().item()

        history["train_loss"].append(train_loss)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        if epoch in checkpoint_epochs:
            checkpoints[epoch] = copy.deepcopy(model)

    return model, {"history": history, "checkpoints": checkpoints}
