"""
Comprehensive Loss Landscape Experiments Suite.
Designed to run fast (< 10-20 seconds total) entirely on CPU.
Produces:
1. 1D Interpolation along optimization path (Trajectory)
2. 1D Linear Mode Connectivity (Loss barrier between two minima)
3. 2D Random Plane comparison (ResNet Skip Connections vs Plain Deep MLP)
4. 2D Planar Interpolation (Plane spanned by Init, Mid-training, Final)
5. Interactive 3D HTML Loss Surface (Plotly)
"""

import os
import time
import torch
import torch.nn as nn
import numpy as np
import loss_landscapes
import loss_landscapes.metrics

from models import DeepMLP
from dataset import get_dataset
from train import train_model
from visualizer import (
    plot_1d_loss_curve,
    plot_2d_contour,
    plot_3d_surface_matplotlib,
    plot_interactive_3d_plotly,
)


def run_experiments(output_dir: str = "outputs", steps_1d: int = 40, steps_2d: int = 25):
    os.makedirs(output_dir, exist_ok=True)
    print("=" * 65)
    print("      LOSS LANDSCAPE EXPLORATION EXPERIMENT SUITE (CPU)")
    print("=" * 65)

    # 1. Dataset setup (2D Moons classification)
    print("\n[1/5] Generating dataset (Non-linear Moons dataset)...")
    X_train, y_train, X_test, y_test = get_dataset(name="moons", n_samples=800, noise=0.2, random_state=42)
    criterion = nn.CrossEntropyLoss()
    
    # Loss metric wrapper for loss-landscapes
    eval_metric = loss_landscapes.metrics.Loss(criterion, X_train, y_train)

    # -------------------------------------------------------------
    # Experiment 1: 1D Interpolation along Training Trajectory
    # -------------------------------------------------------------
    print("\n[2/5] Experiment 1: 1D Interpolation Along Training Trajectory...")
    model_traj = DeepMLP(input_dim=2, hidden_dim=32, num_layers=4, num_classes=2, use_skip=True)
    
    t0 = time.time()
    _, res_traj = train_model(
        model=model_traj,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        optimizer_type="adam",
        lr=0.01,
        epochs=80,
        checkpoint_epochs=[0, 20, 80]
    )
    print(f"   Model trained in {time.time() - t0:.2f}s | Final Test Acc: {res_traj['history']['test_acc'][-1]:.2%}")

    m_init = res_traj["checkpoints"][0]
    m_mid = res_traj["checkpoints"][20]
    m_final = res_traj["checkpoints"][80]

    # Interpolate Init -> Final
    loss_curve_init_final = loss_landscapes.linear_interpolation(
        m_init, m_final, eval_metric, steps=steps_1d, deepcopy_model=True
    )
    plot_1d_loss_curve(
        loss_curve_init_final,
        title="1D Linear Interpolation: Initialization -> Final Model",
        labels=("Initial w0 (Epoch 0)", "Trained w* (Epoch 80)"),
        save_path=os.path.join(output_dir, "exp1_trajectory_init_to_final.png")
    )
    print("   -> Saved exp1_trajectory_init_to_final.png")

    # -------------------------------------------------------------
    # Experiment 2: Linear Mode Connectivity & Loss Barrier
    # -------------------------------------------------------------
    print("\n[3/5] Experiment 2: Linear Mode Connectivity & Loss Barrier (Adam vs SGD)...")
    torch.manual_seed(101)
    m_adam = DeepMLP(input_dim=2, hidden_dim=32, num_layers=4, num_classes=2, use_skip=False)
    m_sgd = DeepMLP(input_dim=2, hidden_dim=32, num_layers=4, num_classes=2, use_skip=False)
    # Start SGD from identical initialization
    m_sgd.load_state_dict(m_adam.state_dict())

    # Train with Adam
    train_model(m_adam, X_train, y_train, X_test, y_test, optimizer_type="adam", lr=0.01, epochs=80)
    # Train with SGD
    train_model(m_sgd, X_train, y_train, X_test, y_test, optimizer_type="sgd", lr=0.05, epochs=80)

    loss_curve_lmc = loss_landscapes.linear_interpolation(
        m_adam, m_sgd, eval_metric, steps=steps_1d, deepcopy_model=True
    )
    plot_1d_loss_curve(
        loss_curve_lmc,
        title="Linear Mode Connectivity: Minimum A (Adam) vs Minimum B (SGD)",
        labels=("Adam Minimum", "SGD Minimum"),
        save_path=os.path.join(output_dir, "exp2_linear_mode_connectivity.png")
    )
    print("   -> Saved exp2_linear_mode_connectivity.png")

    # -------------------------------------------------------------
    # Experiment 3: 2D Loss Landscape: Plain Deep MLP vs ResMLP (Skip Connections)
    # -------------------------------------------------------------
    print("\n[4/5] Experiment 3: 2D Loss Surface: Plain Deep MLP vs ResMLP (Skip Connections)...")
    
    # 3A. Plain Deep MLP (prone to chaotic / sharper landscape)
    torch.manual_seed(42)
    plain_mlp = DeepMLP(input_dim=2, hidden_dim=32, num_layers=6, num_classes=2, use_skip=False)
    train_model(plain_mlp, X_train, y_train, X_test, y_test, optimizer_type="adam", lr=0.008, epochs=80)
    
    loss_plane_plain = loss_landscapes.random_plane(
        plain_mlp, eval_metric, distance=1.0, steps=steps_2d, normalization="filter", deepcopy_model=True
    )
    plot_2d_contour(
        loss_plane_plain,
        title="2D Loss Landscape: Plain Deep MLP (6 layers, No Skips)",
        distance=1.0,
        save_path=os.path.join(output_dir, "exp3_plain_mlp_2d_contour.png")
    )
    plot_3d_surface_matplotlib(
        loss_plane_plain,
        title="3D Loss Landscape: Plain Deep MLP",
        distance=1.0,
        save_path=os.path.join(output_dir, "exp3_plain_mlp_3d_surface.png")
    )

    # 3B. ResMLP with Skip Connections (smoother convex-like bowl)
    torch.manual_seed(42)
    res_mlp = DeepMLP(input_dim=2, hidden_dim=32, num_layers=6, num_classes=2, use_skip=True)
    train_model(res_mlp, X_train, y_train, X_test, y_test, optimizer_type="adam", lr=0.008, epochs=80)
    
    loss_plane_res = loss_landscapes.random_plane(
        res_mlp, eval_metric, distance=1.0, steps=steps_2d, normalization="filter", deepcopy_model=True
    )
    plot_2d_contour(
        loss_plane_res,
        title="2D Loss Landscape: ResMLP (6 layers + Skip Connections)",
        distance=1.0,
        save_path=os.path.join(output_dir, "exp3_resnet_mlp_2d_contour.png")
    )
    plot_3d_surface_matplotlib(
        loss_plane_res,
        title="3D Loss Landscape: ResMLP (Skip Connections)",
        distance=1.0,
        save_path=os.path.join(output_dir, "exp3_resnet_mlp_3d_surface.png")
    )
    print("   -> Saved 2D & 3D comparisons for Plain vs ResMLP")

    # -------------------------------------------------------------
    # Experiment 4: 2D Planar Interpolation & Interactive 3D Plotly Surface
    # -------------------------------------------------------------
    print("\n[5/5] Experiment 4: 2D Planar Interpolation & Interactive 3D HTML...")
    planar_loss = loss_landscapes.planar_interpolation(
        m_init, m_mid, m_final, eval_metric, steps=steps_2d, deepcopy_model=True
    )
    plot_2d_contour(
        planar_loss,
        title="2D Planar Interpolation: Plane Defined by (w_init, w_mid, w_final)",
        distance=1.0,
        save_path=os.path.join(output_dir, "exp4_planar_interpolation.png")
    )
    
    interactive_html_path = os.path.join(output_dir, "loss_landscape_3d_interactive.html")
    plot_interactive_3d_plotly(
        loss_plane_res,
        title="Interactive 3D Loss Surface (ResMLP Minimum)",
        distance=1.0,
        save_html_path=interactive_html_path
    )
    print(f"   -> Saved interactive 3D HTML: {interactive_html_path}")

    print("\n" + "=" * 65)
    print(f"[SUCCESS] All experiments completed. Outputs saved to: {output_dir}")
    print("=" * 65)


if __name__ == "__main__":
    run_experiments()
