# Loss Landscape Explorer (PyTorch + `loss-landscapes`)

A lightweight, CPU-friendly framework for visualizing and exploring the optimization geometry and loss surfaces of Neural Networks using the [`loss-landscapes`](https://github.com/marcellodebernardi/loss-landscapes) library.

---

## 🚀 Key Features & Experiments

1. **1D Linear Trajectory Interpolation**
   - Interpolates between initialization $w_0$ and trained weights $w^*$.
   - Analyzes loss monotonicity along the optimization path.
2. **1D Linear Mode Connectivity (Loss Barrier)**
   - Computes the loss barrier between two different local minima (e.g., Adam vs SGD or different random seeds).
3. **2D Filter-Normalized Loss Surfaces (Li et al., 2018)**
   - Visualizes 2D contour maps and 3D surfaces around converged minima.
   - Compares the sharpness/convexity of **Plain Deep MLPs** vs **Residual MLPs (Skip Connections)**.
4. **2D Planar Interpolation**
   - Evaluates the 2D plane defined by 3 checkpoints in parameter space $(w_{\text{init}}, w_{\text{mid}}, w_{\text{final}})$.
5. **Interactive 3D HTML Visualizations (Plotly)**
   - Rotatable, zoomable 3D loss surface with elevation contours and minimum markers.
6. **Live Real-Time Dashboard (FastAPI + WebSocket)**
   - Two loss surfaces **side-by-side (train / test)** update live while training.
   - **Cross-chart sync**: click any step on one chart → all charts jump to that epoch & highlight it.
   - **Chart styles**: *Classic* (jet surface, black wireframe, white dashed trajectory) or *Modern* (Spectral).
7. **Hard-Loss Experiments**
   - `illustrate_features.py` — automatic detection & classification of loss-landscape features
     (global/local minima, saddle points, sharp vs flat minima, roughness, loss barrier).
   - `plot_synthetic_landscape.py` — reproduce the classic illustration with a synthetic bowl surface.

---

## 📁 Project Structure

```
loss-landscape-explorer/
├── dataset.py                # Synthetic non-linear datasets (Moons, Spirals, Circles)
├── models.py                 # DeepMLP (with/without Skip Connections, BatchNorm) & SimpleCNN
├── train.py                  # Training loop with intermediate checkpoint tracking
├── visualizer.py             # 1D curves, 2D contours, 3D Matplotlib & Plotly renderers
├── live_engine.py            # Real-time streaming generator (per-epoch snapshots, filter-normalized basis)
├── live_server.py            # FastAPI + WebSocket server, optional cloudflared tunnel built-in
├── dashboard.html            # SPA dashboard: train/test 3D+2D, curves, cross-chart selection, style toggle
├── app_live_monitor.py       # Streamlit Web App (legacy, train/test-ready charts)
├── live_terminal_monitor.py  # Real-time Matplotlib desktop live monitoring window
├── trajectory_explorer.py    # Post-hoc interactive 3D optimization trajectory with animation slider
├── experiment_runner.py      # Main pipeline to run static loss landscape experiments
├── plot_synthetic_landscape.py # Reproduce the classic "Loss Landscape + Trajectory" illustration
├── illustrate_features.py    # Hard-loss experiment: detect/classify minima, saddles, barriers
└── outputs/                  # Generated plots and interactive 3D HTML
```

---

## ⚡ Real-Time Live Monitoring (Song song với Training)

### Cách 1: FastAPI Dashboard + WebSocket (khuyên dùng, có thể public qua tunnel)
```bash
python3 live_server.py                 # chỉ chạy local  http://localhost:8502
python3 live_server.py cloudflared     # + tunnel public, in URL https://*.trycloudflare.com
```
Dashboard: **3D + 2D contour cho cả train & test**, learning curves 4 đường,
**click để đồng bộ-cross-chart** (mọi chart nhảy về epoch đã chọn), toggle
**Chart Style** (Classic jet / Modern Spectral), replay slider sau khi train xong.

### Cách 2: Chạy Streamlit Web Dashboard (giao diện khác, port 8501)
```bash
conda run -n env01 streamlit run app_live_monitor.py
```
👉 Mở trình duyệt tại `http://localhost:8501`, chọn tham số và bấm **🚀 Start Live Training & Monitor**. Bạn sẽ thấy bề mặt 3D, đường đồng mức 2D và điểm trọng số di chuyển song song trực tiếp với từng epoch đang train!

### Cách 3: Chạy Real-Time Matplotlib Window (Desktop GUI / Terminal)
```bash
conda run -n env01 python live_terminal_monitor.py
```
👉 Một cửa sổ đồ thị sẽ bật lên và tự động vẽ lại từng step/epoch trong lúc PyTorch đang train.

---

## ⚡ Các tính năng khác (Offline & Analysis)

### 1. Xem lại Quỹ đạo 3D với Slider tương tác
```bash
conda run -n env01 python trajectory_explorer.py
```
Mở [`outputs/loss_trajectory_3d_interactive.html`](file:///E:/projects/datacentric/loss-landscape-explorer/outputs/loss_trajectory_3d_interactive.html).

### 2. Chạy toàn bộ bộ thử nghiệm Loss Landscapes (1D, 2D, ResNet vs Plain MLP)
```bash
conda run -n env01 python experiment_runner.py
```

### 3. Tái hiện ảnh minh họa kinh điển "Loss Landscape + Trajectory"
```bash
python plot_synthetic_landscape.py     # -> outputs/loss_landscape_synthetic.png
```

### 4. Thí nghiệm loss khó: các đặc trưng của loss landscape
```bash
python illustrate_features.py          # -> outputs/features_{3d_surface,2d_contour,mode_connectivity}.png
```
Tự động phát hiện & phân loại cực tiểu toàn cục/cục bộ, yên ngựa, độ cong (sắc vs phẳng),
roughness và loss barrier (linear mode connectivity).

All figures and the interactive 3D HTML file will be saved in `outputs/`.
Open `outputs/loss_landscape_3d_interactive.html` in any web browser to interactively inspect and rotate the 3D loss surface.
