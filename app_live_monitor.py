"""
Streamlit Live Dashboard for Real-Time Loss Trajectory Monitoring.
Visualizes the loss landscape and weight path CONCURRENTLY during PyTorch training.
"""

import time
import streamlit as st
import numpy as np
import torch
import plotly.graph_objects as go

from dataset import get_dataset
from models import DeepMLP
from live_engine import train_with_live_stream

st.set_page_config(page_title="Live Loss Trajectory Monitor", layout="wide", page_icon="📈")

st.title("⚡ Real-Time Loss Landscape & Weight Trajectory Monitor")
st.markdown(
    "Theo dõi **quỹ đạo di chuyển của trọng số song song trực tiếp với quá trình huấn luyện** (CPU real-time streaming)."
)

# Sidebar Configuration
st.sidebar.header("⚙️ Experiment Settings")
dataset_choice = st.sidebar.selectbox("Dataset", ["moons", "circles", "spiral"], index=0)
optimizer_choice = st.sidebar.selectbox("Optimizer", ["Adam", "SGD"], index=0)
lr = st.sidebar.slider("Learning Rate", min_value=0.001, max_value=0.05, value=0.015, step=0.001)
epochs = st.sidebar.slider("Epochs", min_value=10, max_value=100, value=40, step=5)
use_skip = st.sidebar.checkbox("Use Skip Connections (ResNet style)", value=True)
layers = st.sidebar.slider("Network Layers", min_value=2, max_value=8, value=4)
grid_res = st.sidebar.slider("Loss Surface Grid Resolution", min_value=15, max_value=30, value=20)
update_interval = st.sidebar.slider("Surface Re-projection Interval (Epochs)", min_value=1, max_value=10, value=4)

start_btn = st.sidebar.button("🚀 Start Live Training & Monitor", type="primary", use_container_width=True)

# Layout Columns
col_metrics, col_plots = st.columns([1, 3])

with col_metrics:
    st.subheader("📊 Live Metrics")
    metric_epoch = st.empty()
    metric_loss = st.empty()
    metric_acc = st.empty()
    progress_bar = st.progress(0)
    status_text = st.empty()

with col_plots:
    tab_3d, tab_2d, tab_curves = st.tabs(["🌐 3D Loss Landscape (Live)", "🗺️ 2D Contour (Live)", "📈 Loss & Accuracy Curves"])
    with tab_3d:
        plot_3d_container = st.empty()
    with tab_2d:
        plot_2d_container = st.empty()
    with tab_curves:
        plot_curves_container = st.empty()


def render_3d_plotly(step_data):
    loss_grid = step_data["loss_grid"]
    x_range = step_data["x_range"]
    y_range = step_data["y_range"]
    traj_2d = step_data["traj_coords_2d"]
    losses = step_data["losses_history"]

    fig = go.Figure()

    # 1. 3D Surface
    fig.add_trace(
        go.Surface(
            x=x_range,
            y=y_range,
            z=loss_grid,
            colorscale="Spectral_r",
            opacity=0.85,
            showscale=False,
            contours_z=dict(show=True, usecolormap=True, project_z=True),
        )
    )

    # 2. Trajectory Line
    traj_z = np.array(losses) + 0.02
    fig.add_trace(
        go.Scatter3d(
            x=traj_2d[:, 0],
            y=traj_2d[:, 1],
            z=traj_z,
            mode="lines+markers",
            line=dict(color="#ef4444", width=6),
            marker=dict(size=4, color="#ef4444"),
            name="Path",
        )
    )

    # 3. Current Head (Current Weight Position)
    fig.add_trace(
        go.Scatter3d(
            x=[traj_2d[-1, 0]],
            y=[traj_2d[-1, 1]],
            z=[traj_z[-1] + 0.03],
            mode="markers+text",
            marker=dict(size=10, color="#f59e0b", symbol="diamond", line=dict(color="black", width=2)),
            text=[f"Ep {step_data['epoch']}"],
            textposition="top center",
            name="Current Weights",
        )
    )

    fig.update_layout(
        title=f"Live 3D Optimization Trajectory (Epoch {step_data['epoch']}/{step_data['total_epochs']})",
        autosize=True,
        height=580,
        margin=dict(l=10, r=10, b=10, t=40),
        scene=dict(
            xaxis_title="Subspace Dir 1",
            yaxis_title="Subspace Dir 2",
            zaxis_title="Loss",
            camera=dict(eye=dict(x=1.6, y=1.6, z=1.2)),
        ),
    )
    return fig


def render_2d_contour_plotly(step_data):
    loss_grid = step_data["loss_grid"]
    x_range = step_data["x_range"]
    y_range = step_data["y_range"]
    traj_2d = step_data["traj_coords_2d"]

    fig = go.Figure()
    fig.add_trace(
        go.Contour(
            x=x_range,
            y=y_range,
            z=loss_grid,
            colorscale="Spectral_r",
            contours=dict(coloring="heatmap", showlabels=True),
        )
    )

    # Trajectory
    fig.add_trace(
        go.Scatter(
            x=traj_2d[:, 0],
            y=traj_2d[:, 1],
            mode="lines+markers",
            line=dict(color="blue", width=3),
            marker=dict(size=6, color="blue"),
            name="Trajectory",
        )
    )
    # Start & Current
    fig.add_trace(
        go.Scatter(
            x=[traj_2d[0, 0]],
            y=[traj_2d[0, 1]],
            mode="markers",
            marker=dict(size=14, color="green", symbol="circle"),
            name="Start (Ep 0)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[traj_2d[-1, 0]],
            y=[traj_2d[-1, 1]],
            mode="markers",
            marker=dict(size=16, color="red", symbol="star"),
            name=f"Current (Ep {step_data['epoch']})",
        )
    )

    fig.update_layout(
        title=f"Live 2D Loss Contour & Trajectory Path (Epoch {step_data['epoch']})",
        xaxis_title="Direction 1",
        yaxis_title="Direction 2",
        height=580,
        margin=dict(l=10, r=10, b=10, t=40),
    )
    return fig


def render_curves_plotly(step_data):
    epochs_h = step_data["epochs_history"]
    losses_h = step_data["losses_history"]
    accs_h = step_data["accuracies_history"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(x=epochs_h, y=losses_h, mode="lines+markers", name="Loss", line=dict(color="#ef4444", width=2))
    )
    fig.add_trace(
        go.Scatter(
            x=epochs_h,
            y=accs_h,
            mode="lines+markers",
            name="Accuracy",
            yaxis="y2",
            line=dict(color="#10b981", width=2),
        )
    )
    fig.update_layout(
        title="Real-Time Learning Curves",
        xaxis_title="Epoch",
        yaxis=dict(title="Loss", side="left"),
        yaxis2=dict(title="Accuracy", overlaying="y", side="right", range=[0, 1.05]),
        height=580,
        margin=dict(l=10, r=10, b=10, t=40),
    )
    return fig


if start_btn:
    # 1. Dataset
    X_train, y_train, X_test, y_test = get_dataset(dataset_choice, n_samples=800, noise=0.2, random_state=42)

    # 2. Model
    model = DeepMLP(
        input_dim=2,
        hidden_dim=32,
        num_layers=layers,
        num_classes=2,
        use_skip=use_skip,
    )

    # 3. Stream Generator
    stream = train_with_live_stream(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        optimizer_name=optimizer_choice.lower(),
        lr=lr,
        epochs=epochs,
        grid_resolution=grid_res,
        surface_update_interval=update_interval,
    )

    status_text.info("🔄 Training in progress... Monitoring live stream...")

    for snapshot in stream:
        ep = snapshot["epoch"]
        tot = snapshot["total_epochs"]
        loss = snapshot["test_loss"]
        acc = snapshot["test_acc"]

        # Update metrics
        metric_epoch.metric("Current Epoch", f"{ep} / {tot}")
        metric_loss.metric("Test Loss", f"{loss:.4f}")
        metric_acc.metric("Test Accuracy", f"{acc:.2%}")
        progress_bar.progress(ep / tot if tot > 0 else 0)

        # Update Charts
        with plot_3d_container:
            st.plotly_chart(render_3d_plotly(snapshot), use_container_width=True, key=f"3d_{ep}")
        with plot_2d_container:
            st.plotly_chart(render_2d_contour_plotly(snapshot), use_container_width=True, key=f"2d_{ep}")
        with plot_curves_container:
            st.plotly_chart(render_curves_plotly(snapshot), use_container_width=True, key=f"curves_{ep}")

        time.sleep(0.05)  # smooth visual pacing

    status_text.success("✅ Training completed! Final trajectory rendered.")
