"""
Visualization tools for Loss Landscapes:
- 1D Loss curves along optimization path & between minima (Linear Mode Connectivity)
- 2D Contour plots with elevation lines & annotations
- 3D Surface plots (Matplotlib)
- Interactive 3D Surface plots (Plotly HTML)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go


def plot_1d_loss_curve(
    loss_values: np.ndarray,
    title: str = "1D Loss Interpolation",
    x_label: str = "Interpolation Coefficient (alpha)",
    labels: tuple = ("Model A (alpha=0)", "Model B (alpha=1)"),
    save_path: str = None,
):
    """
    Plots 1D loss interpolation curve.
    """
    alphas = np.linspace(0, 1, len(loss_values))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(alphas, loss_values, color="#1f77b4", linewidth=2.5, label="Loss")
    ax.scatter([0, 1], [loss_values[0], loss_values[-1]], color="red", s=60, zorder=5)

    ax.annotate(labels[0], (0, loss_values[0]), textcoords="offset points", xytext=(10, 10),
                arrowprops=dict(arrowstyle="->", color="black"))
    ax.annotate(labels[1], (1, loss_values[-1]), textcoords="offset points", xytext=(-120, 10),
                arrowprops=dict(arrowstyle="->", color="black"))

    # Check for loss barrier (max loss between endpoints)
    endpoint_max = max(loss_values[0], loss_values[-1])
    max_loss = np.max(loss_values)
    barrier = max(0.0, max_loss - endpoint_max)
    ax.set_title(f"{title}\n(Loss Barrier: {barrier:.4f})", fontsize=13, fontweight="bold")
    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Loss", fontsize=11)
    ax.grid(True, linestyle="--", alpha=0.6)
    ax.legend()
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_2d_contour(
    loss_surface: np.ndarray,
    title: str = "2D Loss Landscape Contour",
    distance: float = 1.0,
    save_path: str = None,
):
    """
    Plots 2D contour map of the loss landscape with level lines and color fill.
    """
    steps = loss_surface.shape[0]
    x = np.linspace(-distance, distance, steps)
    y = np.linspace(-distance, distance, steps)
    X, Y = np.meshgrid(x, y)

    fig, ax = plt.subplots(figsize=(8, 7))
    # Log scale or clipped levels for sharp surfaces
    vmin, vmax = np.percentile(loss_surface, [1, 99])
    levels = np.linspace(vmin, vmax, 35)

    cp = ax.contourf(X, Y, loss_surface, levels=levels, cmap="viridis", extend="both")
    cbar = fig.colorbar(cp, ax=ax)
    cbar.set_label("Loss Value", fontsize=11)

    # Contour lines
    ax.contour(X, Y, loss_surface, levels=levels, colors="white", alpha=0.3, linewidths=0.5)

    # Mark center model (0,0)
    ax.plot(0, 0, marker="*", markersize=15, color="red", label="Target Model (Minima)")

    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlabel("Perturbation Direction 1 (Normalized)", fontsize=11)
    ax.set_ylabel("Perturbation Direction 2 (Normalized)", fontsize=11)
    ax.legend(loc="upper right")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_3d_surface_matplotlib(
    loss_surface: np.ndarray,
    title: str = "3D Loss Landscape Surface",
    distance: float = 1.0,
    save_path: str = None,
):
    """
    Plots 3D surface of the loss landscape using Matplotlib 3D.
    """
    steps = loss_surface.shape[0]
    x = np.linspace(-distance, distance, steps)
    y = np.linspace(-distance, distance, steps)
    X, Y = np.meshgrid(x, y)

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    # Clip extreme spikes for clear visualization
    z_clip_max = np.percentile(loss_surface, 95)
    Z = np.clip(loss_surface, np.min(loss_surface), z_clip_max)

    surf = ax.plot_surface(
        X, Y, Z,
        cmap="coolwarm",
        edgecolor="none",
        alpha=0.9,
        antialiased=True,
    )

    # Add minimum point marker
    center_idx = steps // 2
    ax.scatter([0], [0], [Z[center_idx, center_idx]], color="black", s=80, marker="o", label="Center Model")

    ax.set_title(title, fontsize=14, fontweight="bold", pad=15)
    ax.set_xlabel("Dir 1", fontsize=10)
    ax.set_ylabel("Dir 2", fontsize=10)
    ax.set_zlabel("Loss", fontsize=10)
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=10, label="Loss")
    ax.view_init(elev=35, azim=-45)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=200)
        plt.close(fig)
    else:
        plt.show()


def plot_interactive_3d_plotly(
    loss_surface: np.ndarray,
    title: str = "Interactive 3D Loss Landscape",
    distance: float = 1.0,
    save_html_path: str = None,
):
    """
    Creates an interactive 3D rotatable HTML loss landscape using Plotly.
    """
    steps = loss_surface.shape[0]
    x = np.linspace(-distance, distance, steps)
    y = np.linspace(-distance, distance, steps)

    fig = go.Figure(
        data=[
            go.Surface(
                z=loss_surface,
                x=x,
                y=y,
                colorscale="Viridis",
                contours_z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor="limegreen",
                    project_z=True,
                ),
            )
        ]
    )

    # Add center marker
    center_idx = steps // 2
    center_loss = loss_surface[center_idx, center_idx]
    fig.add_trace(
        go.Scatter3d(
            x=[0],
            y=[0],
            z=[center_loss],
            mode="markers+text",
            marker=dict(size=8, color="red", symbol="diamond"),
            text=["Center Minima"],
            textposition="top center",
            name="Model",
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=18, color="#1e293b")),
        autosize=True,
        width=950,
        height=750,
        margin=dict(l=20, r=20, b=20, t=50),
        scene=dict(
            xaxis_title="Direction 1",
            yaxis_title="Direction 2",
            zaxis_title="Loss",
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.2)
            ),
        ),
    )

    if save_html_path:
        os.makedirs(os.path.dirname(save_html_path), exist_ok=True)
        fig.write_html(save_html_path)
    return fig
