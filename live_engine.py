"""
Real-time Online Trajectory Tracking Engine for PyTorch.
Streams weight updates, metrics, and live subspace projections concurrently during training.
"""

import time
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Generator, Dict, Any

from models import DeepMLP


def get_flattened_weights(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable parameters into a 1D tensor."""
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def set_flattened_weights(model: nn.Module, flat_params: torch.Tensor):
    """Load a 1D tensor of parameters back into the model."""
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset:offset + numel].view_as(p.data))
        offset += numel


def filter_normalized_basis(model: nn.Module, anchor_weights: np.ndarray):
    """
    Build an orthogonal 2D basis whose directions are filtered/normalized as in
    Li et al. (2018). Each layer block is random, per-filter normalized, and
    made orthogonal to the anchor (current weights). The pair is scaled so the
    perturbation magnitude is comparable to the anchor weight norm. Without
    this, random unit directions in high-dimensional parameter space (each
    component ~1/sqrt(N)) perturb the weights too little for the loss surface
    to show any valleys or peaks -- it appears flat.
    """
    def _random_norm_dir(seed: int) -> np.ndarray:
        rng = np.random.RandomState(seed)
        blocks = []
        for p in model.parameters():
            v = rng.randn(*p.shape).astype(np.float64)
            if v.ndim >= 2:
                vf = v.reshape(v.shape[0], -1)
                vf /= np.linalg.norm(vf, axis=1, keepdims=True) + 1e-8
            blocks.append(v.reshape(-1))
        v = np.concatenate(blocks)
        # orthogonal to the anchor so the origin of the plot is the current model
        v = v - np.dot(v, anchor_weights) / np.dot(anchor_weights, anchor_weights) * anchor_weights
        return v

    v1 = _random_norm_dir(0)
    v1 = v1 / (np.linalg.norm(v1) + 1e-8)
    v2 = _random_norm_dir(1)
    v2 = v2 - np.dot(v2, v1) * v1
    v2 = v2 / (np.linalg.norm(v2) + 1e-8)

    scale = np.linalg.norm(anchor_weights) * 0.6
    return v1 * scale, v2 * scale


def compute_live_grid_surface(
    model_template: nn.Module,
    anchor_weights: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    X_data: torch.Tensor,
    y_data: torch.Tensor,
    x_range: np.ndarray,
    y_range: np.ndarray,
    criterion: nn.Module,
) -> np.ndarray:
    """
    Computes a 2D loss grid for given subspace directions v1 and v2.
    """
    grid_h = len(y_range)
    grid_w = len(x_range)
    loss_grid = np.zeros((grid_h, grid_w))

    eval_model = copy.deepcopy(model_template)
    eval_model.eval()

    anchor_tensor = torch.tensor(anchor_weights, dtype=torch.float32)
    v1_tensor = torch.tensor(v1, dtype=torch.float32)
    v2_tensor = torch.tensor(v2, dtype=torch.float32)

    with torch.no_grad():
        for i, y_val in enumerate(y_range):
            for j, x_val in enumerate(x_range):
                param_vec = anchor_tensor + x_val * v1_tensor + y_val * v2_tensor
                set_flattened_weights(eval_model, param_vec)
                preds = eval_model(X_data)
                loss_grid[i, j] = criterion(preds, y_data).item()

    return loss_grid


def train_with_live_stream(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    optimizer_name: str = "adam",
    lr: float = 0.01,
    epochs: int = 50,
    batch_size: int = 64,
    grid_resolution: int = 20,
    surface_update_interval: int = 5,
) -> Generator[Dict[str, Any], None, None]:
    """
    Generator that trains the model step-by-step and yields live state snapshots
    CONCURRENTLY at every epoch without waiting for training completion.
    """
    criterion = nn.CrossEntropyLoss()
    if optimizer_name.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Track full trajectory of raw weight vectors
    raw_weights_history = []
    epochs_history = []
    losses_history = []
    accuracies_history = []
    train_losses_history = []
    train_accuracies_history = []

    # Initial snapshot (Epoch 0)
    w0 = get_flattened_weights(model).cpu().numpy()
    raw_weights_history.append(w0)

    model.eval()
    with torch.no_grad():
        train_out = model(X_train)
        init_train_loss = criterion(train_out, y_train).item()
        init_train_acc = (train_out.argmax(dim=-1) == y_train).float().mean().item()
        test_out = model(X_test)
        init_test_loss = criterion(test_out, y_test).item()
        init_test_acc = (test_out.argmax(dim=-1) == y_test).float().mean().item()

    epochs_history.append(0)
    losses_history.append(init_test_loss)
    accuracies_history.append(init_test_acc)
    train_losses_history.append(init_train_loss)
    train_accuracies_history.append(init_train_acc)

    # Fixed 2D subspace whose directions are filter-normalized and scaled to
    # the anchor weight norm. The map keeps a STABLE pose across every update,
    # and the scale makes real valleys/peaks visible (random unit vectors would
    # leave the surface looking flat).
    d1, d2 = filter_normalized_basis(model, w0)

    anchor = w0.copy()
    x_range = np.linspace(-1.5, 1.5, grid_resolution)
    y_range = np.linspace(-1.5, 1.5, grid_resolution)
    current_loss_grid_test = compute_live_grid_surface(
        model, anchor, d1, d2, X_test, y_test, x_range, y_range, criterion
    )
    current_loss_grid_train = compute_live_grid_surface(
        model, anchor, d1, d2, X_train, y_train, x_range, y_range, criterion
    )

    # Yield initial state
    yield {
        "epoch": 0,
        "total_epochs": epochs,
        "train_loss": init_train_loss,
        "test_loss": init_test_loss,
        "test_acc": init_test_acc,
        "train_acc": init_train_acc,
        "epochs_history": list(epochs_history),
        "losses_history": list(losses_history),
        "accuracies_history": list(accuracies_history),
        "train_losses_history": list(train_losses_history),
        "train_accuracies_history": list(train_accuracies_history),
        "traj_coords_2d": np.array([[0.0, 0.0]]),
        "x_range": x_range,
        "y_range": y_range,
        "loss_grid": current_loss_grid_test,
        "loss_grid_train": current_loss_grid_train,
        "status": "training",
    }

    # Training loop across epochs
    for epoch in range(1, epochs + 1):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            pred = model(bx)
            loss = criterion(pred, by)
            loss.backward()
            optimizer.step()

        # Eval on both splits (exact, consistent with the surface grids)
        model.eval()
        with torch.no_grad():
            out_train = model(X_train)
            train_loss = criterion(out_train, y_train).item()
            train_acc = (out_train.argmax(dim=-1) == y_train).float().mean().item()
            out_test = model(X_test)
            test_loss = criterion(out_test, y_test).item()
            test_acc = (out_test.argmax(dim=-1) == y_test).float().mean().item()

        current_w = get_flattened_weights(model).cpu().numpy()
        raw_weights_history.append(current_w)
        epochs_history.append(epoch)
        losses_history.append(test_loss)
        accuracies_history.append(test_acc)
        train_losses_history.append(train_loss)
        train_accuracies_history.append(train_acc)

        # Project onto a FIXED 2D basis (random orthogonal pair chosen once at
        # start). The loss surface therefore keeps a STABLE pose across every
        # update instead of being re-fit (and morphing) every epoch.
        v1 = d1
        v2 = d2
        traj_2d = np.array([[np.dot(w - w0, v1), np.dot(w - w0, v2)] for w in raw_weights_history])

        # Recalculate loss grid at specified intervals or final epoch
        if epoch % surface_update_interval == 0 or epoch == epochs:
            x_min, x_max = traj_2d[:, 0].min(), traj_2d[:, 0].max()
            y_min, y_max = traj_2d[:, 1].min(), traj_2d[:, 1].max()
            x_margin = max(abs(x_max - x_min) * 0.4, 0.5)
            y_margin = max(abs(y_max - y_min) * 0.4, 0.5)

            # Expand-only viewing window: the view pans/zooms out monotonically,
            # so the surface never "jumps back" to a new pose between updates.
            x_range = np.linspace(
                min(x_min - x_margin, x_range[0]),
                max(x_max + x_margin, x_range[-1]),
                grid_resolution,
            )
            y_range = np.linspace(
                min(y_min - y_margin, y_range[0]),
                max(y_max + y_margin, y_range[-1]),
                grid_resolution,
            )

            current_loss_grid_test = compute_live_grid_surface(
                model, w0, v1, v2, X_test, y_test, x_range, y_range, criterion
            )
            current_loss_grid_train = compute_live_grid_surface(
                model, w0, v1, v2, X_train, y_train, x_range, y_range, criterion
            )

        # Yield real-time snapshot
        yield {
            "epoch": epoch,
            "total_epochs": epochs,
            "train_loss": train_loss,
            "test_loss": test_loss,
            "test_acc": test_acc,
            "train_acc": train_acc,
            "epochs_history": list(epochs_history),
            "losses_history": list(losses_history),
            "accuracies_history": list(accuracies_history),
            "train_losses_history": list(train_losses_history),
            "train_accuracies_history": list(train_accuracies_history),
            "traj_coords_2d": traj_2d,
            "x_range": x_range,
            "y_range": y_range,
            "loss_grid": current_loss_grid_test,
            "loss_grid_train": current_loss_grid_train,
            "status": "training" if epoch < epochs else "completed",
        }
