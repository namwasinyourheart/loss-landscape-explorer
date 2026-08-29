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
