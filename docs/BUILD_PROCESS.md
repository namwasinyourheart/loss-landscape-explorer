# Quá trình xây dựng Live Loss Landscape Monitor

## 1. Xuất phát & vấn đề
- Dự án gốc: Streamlit `app_live_monitor.py` + `live_engine.py` stream snapshot mỗi epoch, render lại toàn bộ `st.plotly_chart` (go.Surface WebGL) mỗi step.
- Triệu chứng: chart nhấp nháy liên tục, mỗi lần refresh thấy “pose” loss khác. Nguyên nhân: (1) `live_engine` re-fit PCA + đổi `anchor` mỗi epoch → basis chiếu thay đổi, surface biến dạng; (2) Streamlit hủy/dựng lại DOM chart mỗi `st.plotly_chart` → WebGL teardown.

## 2. Giai đoạn 1 — Ổn định pose (`live_engine.py`)
- Giữ basis cố định: cặp trực giao ngẫu nhiên `d1,d2` + `anchor=w0` chọn 1 lần đầu.
- Chiếu trajectory: `traj = (w - w0)·[v1,v2]` cho mọi epoch.
- Window view chỉ mở rộng đơn điệu (expand-only): `x_range = linspace(min(x_min-margin, prev_min), max(x_max+margin, prev_max))`. Không còn “nhảy về”.

## 3. Giai đoạn 2 — Giảm flicker trên Streamlit (`app_live_monitor.py`)
- Trước: render 3 chart nặng mỗi epoch → flicker nặng.
- Sau: metrics/live progress vẫn tick từng epoch; 3D/2D chỉ refresh khi `epoch % interval==0` hoặc epoch cuối (stable pose nên refresh gần như đồng nhất). Thêm `time.sleep(0.05)` pacing.

## 4. Giai đoạn 3 — Replay mượt, không flicker
- Thêm `build_3d_figure / build_2d_figure / build_curves_figure` dùng Plotly frames + `updatemenus` (▶ Play/⏸) + slider epoch.
- Trong lúc training: chart hiện live theo nhịp interval. Khi xong: thay bằng 1 figure duy nhất animate in-place (không rebuild DOM).

## 5. Giai đoạn 4 — Thoát giới hạn Streamlit → SPA FastAPI + WebSocket
- Streamlit không hỗ trợ update tại chỗ → quyết định rewrite SPA nhẹ:
  - Backend `live_server.py`: FastAPI, `POST /start`/`/stop`, `WebSocket /ws`, training chạy thread nền, broadcast queue relay tới mọi client (`asyncio.Queue` + `run_coroutine_threadsafe`).
  - Snapshot serialize: numpy → list, gửi JSON `{event, epoch, traj_x/y, x_range, y_range, loss_grid, ...}`.
  - Frontend `dashboard.html`: HTML/CSS/JS thuần, load `plotly-2.35.2.min.js` CDN, kết nối `wss://.../ws`, nhận snapshot → `Plotly.react()` in-place (giữ camera, không teardown). Replay box (range slider + Play/Pause) sau khi `finished`.
- Deploy: `uvicorn 0.0.0.0:8502`, expose qua `cloudflared tunnel --url http://localhost:8502` (không cần ngrok), Streamlit cũ giữ `8501` để so sánh.

## 6. Dọn dẹp
- Xóa `__pycache__/`, `*.pyc/*.pyo` (đã ignore bởi `.gitignore`).
- Kiểm thử: WebSocket local `ws://localhost:8502/ws` + public `wss://*.trycloudflare.com/ws` đều `connected`; HTTP GET `/` 200.

## 7. Giai đoạn 5 — Cross-chart sync selection (`dashboard.html`)
- Thêm state `selectedIdx` (index vào `history`). Click vào một step trên bất kỳ chart nào
  (3D path / 2D trajectory / bất kỳ đường learning-curve nào) → tất cả chart đồng loạt
  nhảy về frame epoch đó và highlight:
  - 3D: marker chữ thập vàng trên quỹ đạo; 2D: chấm vàng trên trajectory.
  - Curves: đường dashed dọc qua đúng epoch + chấm vàng trên cả 4 đường.
  - Metrics + slider Replay cũng cập nhật theo (`selectSnapshot`).
- Dùng `plotly_click`, lọc theo `data.name` → `pointNumber` (= index history) nên mọi
  chart luôn đồng bộ, không cần đổi format snapshot.

## 8. Giai đoạn 6 — Tách 2 bộ chart Train/Test (side-by-side)
- Vấn đề: trước đây bề mặt 3D dùng **train** grid nhưng độ cao trajectory dùng **test**
  loss → điểm không nằm trên surface (nhất là epoch 0).
- `live_engine.py`: ghi thêm `train_losses_history`, `train_accuracies_history`,
  `loss_grid_train`; loss/acc train tính bằng eval đầy đủ (khớp với grid, không phải
  trung bình batch). Grid `loss_grid` giữ nguyên = **test**.
- `live_server.py`: serialize các key mới (`loss_grid_train`, `train_losses_history`,
  `train_accuracies_history`, `train_acc`, `train_loss`).
- `dashboard.html`: 2 bộ chart cạnh nhau — 3D train/test + 2D contour train/test +
  Learning curves 4 đường (Loss/Acc train & test). Cross-click hoạt động trên cả 6 chart.

## 9. Giai đoạn 7 — Loss surface "gồ ghề" thật (filter normalization)
- Vấn đề: basis chiếu là vector **unit** ngẫu nhiên trong không gian nhiều chiều
  (mỗi thành phần ~`1/√N`), nhiễu loạn quá nhỏ so với trọng số → surface gần như phẳng
  (đo được range loss chỉ `0.02–0.1`).
- `live_engine.filter_normalized_basis()` (Li et al. 2018): direction được chuẩn hóa theo
  từng filter, trực giao với anchor `w0`, và **scale `0.6·‖w0‖`**. Range loss tăng lên
  `0.6→1.5+` → ngọn núi/thung lũng hiện rõ. Basis vẫn cố định → pose ổn định.
- `dashboard.html.clipGrid()`: nén đỉnh ngoại lai (clip 97%) khi tô màu → tương phản tốt.

## 10. Giai đoạn 8 — Chart style toggle Classic/Modern
- Sidebar thêm dropdown **Chart Style**:
  - `classic` (mặc định): surface màu `Jet`, lưới đen (contours x/y), trajectory **đứt
    trắng**, marker tròn trắng viền đen ở Start/Current — đúng kiểu minh họa kinh điển.
  - `modern`: giữ nguyên `Spectral_r` cũ.
- Đổi style tức thì (`styleMode` + `lastSnap`), không cần train lại.

## 11. Giai đoạn 9 — Thí nghiệm loss khó & ảnh minh họa
- `plot_synthetic_landscape.py`: tái hiện ảnh minh họa kinh điển
  (surface jet + wireframe đen + trajectory trắng đứt) cho một hàm bowl+gợn sóng.
  Đầu ra `outputs/loss_landscape_synthetic.png`.
- `illustrate_features.py`: hàm loss đa cực trị (bowl + 3 basin Gaussian sắc/phẳng/cạn +
  roughness); **tự động phát hiện & định loại critical points** (Newton + Hessian):
  11 minima, 16 saddles, 5 maxima; thể hiện cực tiểu toàn cục/cục bộ, yên ngựa,
  sắc vs phẳng, đa cực trị (GD paths), và linear mode connectivity / loss barrier.
  Đầu ra `outputs/features_{3d_surface,2d_contour,mode_connectivity}.png`.

## 12. Giai đoạn 10 — Tunnel tích hợp
- `python3 live_server.py cloudflared` (hoặc `--tunnel`): `start_cloudflared()` mở
  `cloudflared tunnel --url http://localhost:8502` tự động trong subprocess, in ngay
  public URL khi tunnel cấp (`https://*.trycloudflare.com`), `terminate()` khi server tắt.
- Thiếu `cloudflared` trên PATH → cảnh báo và chạy local bình thường.
- Mẹo: không có `lsof`/`ss` → tìm PID giữ port qua `/proc/net/tcp` + scan `/proc/<pid>/fd`.
