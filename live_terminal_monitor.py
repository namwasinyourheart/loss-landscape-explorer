"""
Standalone Real-Time Loss Trajectory Monitor (Matplotlib Desktop Window / CLI).
Updates the 2D contour map and weight trajectory dynamically at EVERY epoch during training.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
import torch

from dataset import get_dataset
from models import DeepMLP
from live_engine import train_with_live_stream


def run_realtime_matplotlib_monitor(epochs: int = 40, lr: float = 0.015):
    print("=" * 65)
    print("   REAL-TIME LOSS TRAJECTORY LIVE MONITOR (CONCURRENT STREAM)")
    print("=" * 65)

    # 1. Dataset
    X_train, y_train, X_test, y_test = get_dataset("moons", n_samples=800, noise=0.2, random_state=42)

    # 2. Model
    torch.manual_seed(42)
    model = DeepMLP(input_dim=2, hidden_dim=32, num_layers=4, num_classes=2, use_skip=True)

    # 3. Stream Generator
    stream = train_with_live_stream(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        optimizer_name="adam",
        lr=lr,
        epochs=epochs,
        grid_resolution=20,
        surface_update_interval=4,
    )

    # Enable interactive mode for real-time Matplotlib rendering
    plt.ion()
    fig, (ax_traj, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))
    fig.canvas.manager.set_window_title("Real-Time PyTorch Loss Trajectory Monitor")

    print(f"Starting real-time training for {epochs} epochs...")

    for snapshot in stream:
        ep = snapshot["epoch"]
        tot = snapshot["total_epochs"]
        loss_val = snapshot["test_loss"]
        acc_val = snapshot["test_acc"]
        traj_2d = snapshot["traj_coords_2d"]
        loss_grid = snapshot["loss_grid"]
        x_range = snapshot["x_range"]
        y_range = snapshot["y_range"]
        X_g, Y_g = np.meshgrid(x_range, y_range)

        # Clear axes
        ax_traj.clear()
        ax_loss.clear()

        # Plot 1: 2D Contour & Live Trajectory
        vmin, vmax = np.percentile(loss_grid, [2, 98])
        levels = np.linspace(vmin, vmax, 25)
        ax_traj.contourf(X_g, Y_g, loss_grid, levels=levels, cmap="Spectral_r", alpha=0.85)
        ax_traj.contour(X_g, Y_g, loss_grid, levels=levels, colors="white", alpha=0.2, linewidths=0.5)

        # Draw Trajectory path up to current epoch
        ax_traj.plot(traj_2d[:, 0], traj_2d[:, 1], color="#1e3a8a", linewidth=2.5, label="Trajectory Path")
        # Start marker
        ax_traj.scatter(traj_2d[0, 0], traj_2d[0, 1], color="green", s=100, zorder=6, label="Start (Ep 0)")
        # Current active weight marker
        ax_traj.scatter(traj_2d[-1, 0], traj_2d[-1, 1], color="red", s=140, marker="*", zorder=7, label=f"Current (Ep {ep})")

        ax_traj.set_title(f"Loss Landscape & Path (Epoch {ep}/{tot})", fontsize=12, fontweight="bold")
        ax_traj.set_xlabel("Subspace Dir 1", fontsize=10)
        ax_traj.set_ylabel("Subspace Dir 2", fontsize=10)
        ax_traj.legend(loc="upper right", fontsize=8)

        # Plot 2: Learning Curves (Loss & Accuracy)
        ax_loss.plot(snapshot["epochs_history"], snapshot["losses_history"], color="#dc2626", label="Test Loss", linewidth=2)
        ax_loss.set_title(f"Live Loss: {loss_val:.4f} | Acc: {acc_val:.1%}", fontsize=12, fontweight="bold")
        ax_loss.set_xlabel("Epoch", fontsize=10)
        ax_loss.set_ylabel("Loss", fontsize=10, color="#dc2626")
        ax_loss.grid(True, linestyle=":", alpha=0.6)

        ax_acc = ax_loss.twinx()
        ax_acc.plot(snapshot["epochs_history"], snapshot["accuracies_history"], color="#16a34a", label="Test Accuracy", linewidth=2, linestyle="--")
        ax_acc.set_ylabel("Accuracy", fontsize=10, color="#16a34a")
        ax_acc.set_ylim(0.0, 1.05)

        plt.tight_layout()
        plt.pause(0.05)  # flush GUI events

        print(f"   [Epoch {ep:02d}/{tot:02d}] Loss: {loss_val:.4f} | Acc: {acc_val:.2%} | Traj Points: {len(traj_2d)}")

    # Save final snapshot
    final_save_path = "outputs/live_stream_final_state.png"
    plt.savefig(final_save_path, dpi=200)
    print(f"\n[DONE] Final state saved to: {final_save_path}")
    plt.ioff()
    plt.close(fig)


if __name__ == "__main__":
    run_realtime_matplotlib_monitor(epochs=40)
