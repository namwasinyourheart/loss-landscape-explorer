"""
Optimization Trajectory Explorer & Interactive 3D Loss Landscape.
Visualizes the step-by-step optimization path (weights trajectory)
projected onto the 2D PCA loss surface with interactive animations and sliders.
"""

import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.decomposition import PCA
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from dataset import get_dataset
from models import DeepMLP


def get_flattened_weights(model: nn.Module) -> torch.Tensor:
    """Flatten all trainable parameters of a model into a single 1D tensor."""
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def set_flattened_weights(model: nn.Module, flat_params: torch.Tensor):
    """Load a 1D tensor of parameters back into the model."""
    offset = 0
    for p in model.parameters():
        numel = p.numel()
        p.data.copy_(flat_params[offset:offset + numel].view_as(p.data))
        offset += numel


def train_and_record_trajectory(
    model: nn.Module,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    optimizer_name: str = "adam",
    lr: float = 0.01,
    epochs: int = 60,
    record_every_epoch: int = 1,
):
    """
    Train model and record weights, loss, and accuracy at every step.
    """
    criterion = nn.CrossEntropyLoss()
    if optimizer_name.lower() == "adam":
        optimizer = optim.Adam(model.parameters(), lr=lr)
    elif optimizer_name.lower() == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Unknown optimizer: {optimizer_name}")

    dataset = torch.utils.data.TensorDataset(X_train, y_train)
    loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=True)

    trajectory = []
    losses = []
    accuracies = []
    epochs_recorded = []

    # Record initial state (Epoch 0)
    model.eval()
    with torch.no_grad():
        out = model(X_test)
        init_loss = criterion(out, y_test).item()
        init_acc = (out.argmax(dim=-1) == y_test).float().mean().item()

    trajectory.append(get_flattened_weights(model).cpu().numpy())
    losses.append(init_loss)
    accuracies.append(init_acc)
    epochs_recorded.append(0)

    # Training loop
    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            optimizer.step()

        if epoch % record_every_epoch == 0:
            model.eval()
            with torch.no_grad():
                out = model(X_test)
                ep_loss = criterion(out, y_test).item()
                ep_acc = (out.argmax(dim=-1) == y_test).float().mean().item()

            trajectory.append(get_flattened_weights(model).cpu().numpy())
            losses.append(ep_loss)
            accuracies.append(ep_acc)
            epochs_recorded.append(epoch)

    return np.array(trajectory), losses, accuracies, epochs_recorded, model


def compute_trajectory_loss_surface(
    model_template: nn.Module,
    trajectory_weights: np.ndarray,
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    grid_steps: int = 30,
    margin_ratio: float = 0.35,
):
    """
    Compute 2D PCA subspace from the optimization trajectory and evaluate loss grid.
    """
    # 1. PCA on trajectory weight vectors
    final_weights = trajectory_weights[-1]
    # Centered around the final minimum
    centered_traj = trajectory_weights - final_weights
    pca = PCA(n_components=2)
    traj_coords_2d = pca.fit_transform(centered_traj)

    # Get basis vectors in parameter space
    v1 = pca.components_[0]  # 1st Principal Component
    v2 = pca.components_[1]  # 2nd Principal Component

    explained_var = pca.explained_variance_ratio_
    print(f"   PCA Explained Variance: PC1={explained_var[0]:.1%}, PC2={explained_var[1]:.1%}")

    # 2. Define 2D grid covering the entire trajectory with margin
    x_min, x_max = traj_coords_2d[:, 0].min(), traj_coords_2d[:, 0].max()
    y_min, y_max = traj_coords_2d[:, 1].min(), traj_coords_2d[:, 1].max()

    x_span = max(abs(x_max - x_min), 0.1)
    y_span = max(abs(y_max - y_min), 0.1)

    x_range = np.linspace(x_min - margin_ratio * x_span, x_max + margin_ratio * x_span, grid_steps)
    y_range = np.linspace(y_min - margin_ratio * y_span, y_max + margin_ratio * y_span, grid_steps)
    X_grid, Y_grid = np.meshgrid(x_range, y_range)

    # 3. Compute loss at each grid point
    criterion = nn.CrossEntropyLoss()
    loss_grid = np.zeros((grid_steps, grid_steps))
    
    final_weights_tensor = torch.tensor(final_weights, dtype=torch.float32)
    v1_tensor = torch.tensor(v1, dtype=torch.float32)
    v2_tensor = torch.tensor(v2, dtype=torch.float32)

    model_eval = copy_model = nn.Sequential(*list(model_template.children()))
    # We can clone model_template
    import copy
    eval_model = copy.deepcopy(model_template)
    eval_model.eval()

    with torch.no_grad():
        for i in range(grid_steps):
            for j in range(grid_steps):
                x_coord = X_grid[i, j]
                y_coord = Y_grid[i, j]
                grid_param = final_weights_tensor + x_coord * v1_tensor + y_coord * v2_tensor
                set_flattened_weights(eval_model, grid_param)
                out = eval_model(X_train)
                loss_val = criterion(out, y_train).item()
                loss_grid[i, j] = loss_val

    # Also compute trajectory z values (actual loss along trajectory)
    traj_z = []
    for w in trajectory_weights:
        w_tensor = torch.tensor(w, dtype=torch.float32)
        set_flattened_weights(eval_model, w_tensor)
        with torch.no_grad():
            l_val = criterion(eval_model(X_train), y_train).item()
            traj_z.append(l_val)
    traj_z = np.array(traj_z)

    return {
        "x_range": x_range,
        "y_range": y_range,
        "X_grid": X_grid,
        "Y_grid": Y_grid,
        "loss_grid": loss_grid,
        "traj_coords_2d": traj_coords_2d,
        "traj_z": traj_z,
        "explained_var": explained_var,
    }


def create_interactive_trajectory_3d(
    surface_data: dict,
    epochs_recorded: list,
    losses: list,
    accuracies: list,
    title: str = "Interactive Trajectory: Optimization Path over Loss Landscape",
    save_html_path: str = "outputs/trajectory_loss_3d_interactive.html",
):
    """
    Builds an interactive 3D Plotly visualization with an animated Play/Pause slider
    showing the weight parameters moving across epochs/steps.
    """
    X_grid = surface_data["X_grid"]
    Y_grid = surface_data["Y_grid"]
    loss_grid = surface_data["loss_grid"]
    traj_2d = surface_data["traj_coords_2d"]
    traj_z = surface_data["traj_z"]
    n_frames = len(traj_2d)

    # 1. Base 3D Surface
    surface_trace = go.Surface(
        x=surface_data["x_range"],
        y=surface_data["y_range"],
        z=loss_grid,
        colorscale="Spectral_r",
        opacity=0.88,
        showscale=True,
        colorbar=dict(title="Loss", len=0.7),
        contours_z=dict(
            show=True,
            usecolormap=True,
            highlightcolor="limegreen",
            project_z=True,
        ),
        name="Loss Surface",
    )

    # 2. Full Trajectory Path (faint glowing line for reference)
    path_trace = go.Scatter3d(
        x=traj_2d[:, 0],
        y=traj_2d[:, 1],
        z=traj_z + 0.02,  # slight elevation so it sits above surface
        mode="lines",
        line=dict(color="#2563eb", width=6, dash="dash"),
        name="Optimization Path",
        hoverinfo="none",
    )

    # 3. Initial Active Trajectory Segment (Step 0)
    current_path_trace = go.Scatter3d(
        x=[traj_2d[0, 0]],
        y=[traj_2d[0, 1]],
        z=[traj_z[0] + 0.03],
        mode="lines+markers",
        line=dict(color="#ef4444", width=7),
        marker=dict(size=4, color="#ef4444"),
        name="Current Trajectory",
    )

    # 4. Moving Ball (Current Model State)
    ball_trace = go.Scatter3d(
        x=[traj_2d[0, 0]],
        y=[traj_2d[0, 1]],
        z=[traj_z[0] + 0.05],
        mode="markers+text",
        marker=dict(size=12, color="#f59e0b", symbol="diamond", line=dict(color="black", width=2)),
        text=[f"Epoch {epochs_recorded[0]}"],
        textposition="top center",
        name="Model Weight State",
        hovertemplate=(
            f"<b>Step/Epoch {epochs_recorded[0]}</b><br>"
            + f"Loss: {losses[0]:.4f}<br>"
            + f"Test Acc: {accuracies[0]:.1%}<br>"
            + "<extra></extra>"
        ),
    )

    fig = go.Figure(
        data=[surface_trace, path_trace, current_path_trace, ball_trace]
    )

    # 5. Build Animation Frames
    frames = []
    for k in range(n_frames):
        frame_hover = (
            f"<b>Epoch: {epochs_recorded[k]}</b><br>"
            + f"Loss: {losses[k]:.4f}<br>"
            + f"Test Acc: {accuracies[k]:.1%}<extra></extra>"
        )
        frame = go.Frame(
            data=[
                surface_trace,
                path_trace,
                go.Scatter3d(
                    x=traj_2d[:k + 1, 0],
                    y=traj_2d[:k + 1, 1],
                    z=traj_z[:k + 1] + 0.03,
                    mode="lines+markers",
                    line=dict(color="#ef4444", width=7),
                    marker=dict(size=5, color="#ef4444"),
                ),
                go.Scatter3d(
                    x=[traj_2d[k, 0]],
                    y=[traj_2d[k, 1]],
                    z=[traj_z[k] + 0.05],
                    mode="markers+text",
                    marker=dict(size=12, color="#f59e0b", symbol="diamond", line=dict(color="black", width=2)),
                    text=[f"Epoch {epochs_recorded[k]}"],
                    textposition="top center",
                    hovertemplate=frame_hover,
                ),
            ],
            name=f"frame_{k}",
        )
        frames.append(frame)

    fig.frames = frames

    # 6. Sliders and Play/Pause Controls
    sliders = [
        dict(
            steps=[
                dict(
                    method="animate",
                    args=[
                        [f"frame_{k}"],
                        dict(
                            mode="immediate",
                            frame=dict(duration=100, redraw=True),
                            transition=dict(duration=0),
                        ),
                    ],
                    label=f"Ep {epochs_recorded[k]}",
                )
                for k in range(n_frames)
            ],
            active=0,
            transition=dict(duration=0),
            x=0.1,
            y=0,
            currentvalue=dict(font=dict(size=14), prefix="Epoch: ", visible=True, xanchor="right"),
            len=0.88,
        )
    ]

    fig.update_layout(
        title=dict(
            text=f"{title}<br><sup>PC1: {surface_data['explained_var'][0]:.1%} | PC2: {surface_data['explained_var'][1]:.1%} variance explained</sup>",
            font=dict(size=17, color="#1e293b"),
        ),
        width=1000,
        height=800,
        margin=dict(l=10, r=10, b=30, t=70),
        scene=dict(
            xaxis_title="PCA Direction 1 (Major Movement)",
            yaxis_title="PCA Direction 2 (Minor Movement)",
            zaxis_title="Loss",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.3)),
        ),
        updatemenus=[
            dict(
                type="buttons",
                showactive=False,
                x=0.08,
                y=0.05,
                xanchor="right",
                yanchor="top",
                buttons=[
                    dict(
                        label="▶ Play",
                        method="animate",
                        args=[
                            None,
                            dict(
                                frame=dict(duration=150, redraw=True),
                                fromcurrent=True,
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                    dict(
                        label="⏸ Pause",
                        method="animate",
                        args=[
                            [None],
                            dict(
                                mode="immediate",
                                frame=dict(duration=0, redraw=False),
                                transition=dict(duration=0),
                            ),
                        ],
                    ),
                ],
            )
        ],
        sliders=sliders,
    )

    if save_html_path:
        os.makedirs(os.path.dirname(save_html_path), exist_ok=True)
        fig.write_html(save_html_path)
        print(f"   -> Saved interactive 3D animation HTML: {save_html_path}")

    return fig


def plot_static_2d_trajectory(
    surface_data: dict,
    epochs_recorded: list,
    save_path: str = "outputs/trajectory_2d_contour.png",
):
    """
    Saves a high-res 2D contour map showing the trajectory vector arrows from start to finish.
    """
    X_grid = surface_data["X_grid"]
    Y_grid = surface_data["Y_grid"]
    loss_grid = surface_data["loss_grid"]
    traj_2d = surface_data["traj_coords_2d"]

    fig, ax = plt.subplots(figsize=(9, 7))
    vmin, vmax = np.percentile(loss_grid, [2, 98])
    levels = np.linspace(vmin, vmax, 35)

    cp = ax.contourf(X_grid, Y_grid, loss_grid, levels=levels, cmap="Spectral_r", alpha=0.9)
    cbar = fig.colorbar(cp, ax=ax)
    cbar.set_label("Loss Value", fontsize=11)

    # Contour lines
    ax.contour(X_grid, Y_grid, loss_grid, levels=levels, colors="white", alpha=0.25, linewidths=0.5)

    # Plot trajectory path
    ax.plot(traj_2d[:, 0], traj_2d[:, 1], color="#1e3a8a", linestyle="-", linewidth=2.5, alpha=0.8, label="Trajectory")
    
    # Plot arrows along the path
    step_skip = max(1, len(traj_2d) // 8)
    for i in range(0, len(traj_2d) - step_skip, step_skip):
        dx = traj_2d[i + step_skip, 0] - traj_2d[i, 0]
        dy = traj_2d[i + step_skip, 1] - traj_2d[i, 1]
        ax.arrow(
            traj_2d[i, 0], traj_2d[i, 1], dx * 0.7, dy * 0.7,
            head_width=0.03 * (X_grid.max() - X_grid.min()),
            head_length=0.04 * (Y_grid.max() - Y_grid.min()),
            fc="#dc2626", ec="#dc2626", zorder=6
        )

    # Mark Start (Epoch 0) and End
    ax.scatter(traj_2d[0, 0], traj_2d[0, 1], color="green", s=130, zorder=7, marker="o", label=f"Start (Ep {epochs_recorded[0]})")
    ax.scatter(traj_2d[-1, 0], traj_2d[-1, 1], color="red", s=180, zorder=7, marker="*", label=f"End Minima (Ep {epochs_recorded[-1]})")

    ax.set_title("Optimization Path Projected on 2D Loss Surface (PCA Subspace)", fontsize=13, fontweight="bold")
    ax.set_xlabel("PCA Direction 1 (Major Trajectory Axis)", fontsize=11)
    ax.set_ylabel("PCA Direction 2 (Minor Trajectory Axis)", fontsize=11)
    ax.legend(loc="upper right", framealpha=0.9)
    ax.grid(True, linestyle=":", alpha=0.5)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
        print(f"   -> Saved static 2D trajectory contour: {save_path}")


def run_trajectory_experiment(output_dir: str = "outputs"):
    print("=" * 65)
    print("   OPTIMIZATION TRAJECTORY LOSS LANDSCAPE EXPLORATION (CPU)")
    print("=" * 65)

    # 1. Dataset
    print("\n[1/3] Loading dataset...")
    X_train, y_train, X_test, y_test = get_dataset("moons", n_samples=800, noise=0.2, random_state=42)

    # 2. Model & Trajectory Training
    print("[2/3] Training model and capturing step-by-step weight trajectory...")
    torch.manual_seed(42)
    model = DeepMLP(input_dim=2, hidden_dim=32, num_layers=4, num_classes=2, use_skip=True)

    t0 = time.time()
    traj_weights, losses, accs, epochs_recorded, trained_model = train_and_record_trajectory(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        optimizer_name="adam",
        lr=0.012,
        epochs=50,
        record_every_epoch=1,
    )
    print(f"   Training completed in {time.time() - t0:.2f}s across {len(epochs_recorded)} recorded checkpoints.")
    print(f"   Initial: Loss={losses[0]:.4f}, Acc={accs[0]:.1%} -> Final: Loss={losses[-1]:.4f}, Acc={accs[-1]:.1%}")

    # 3. Loss surface on PCA plane
    print("\n[3/3] Computing 2D PCA Loss Surface along trajectory...")
    t_surf = time.time()
    surface_data = compute_trajectory_loss_surface(
        model_template=model,
        trajectory_weights=traj_weights,
        X_train=X_train,
        y_train=y_train,
        grid_steps=26,  # 26x26 = 676 quick evaluations on CPU
    )
    print(f"   Surface evaluated in {time.time() - t_surf:.2f}s")

    # Generate Visualizations
    html_file = os.path.join(output_dir, "loss_trajectory_3d_interactive.html")
    png_file = os.path.join(output_dir, "loss_trajectory_2d_contour.png")

    plot_static_2d_trajectory(surface_data, epochs_recorded, save_path=png_file)
    create_interactive_trajectory_3d(surface_data, epochs_recorded, losses, accs, save_html_path=html_file)

    print("\n" + "=" * 65)
    print(f"[SUCCESS] Trajectory visualization ready!")
    print(f"   Interactive 3D HTML: {html_file}")
    print(f"   Static 2D Contour:  {png_file}")
    print("=" * 65)


if __name__ == "__main__":
    run_trajectory_experiment()
