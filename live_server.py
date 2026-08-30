"""
FastAPI + WebSocket live loss-landscape monitor (SPA).

Serves a self-contained dashboard (dashboard.html) and streams training
snapshots to every connected WebSocket client concurrently with training.
Charts are updated in-place on the client via Plotly.react -> no flicker,
camera view is preserved.
"""

import asyncio
import re
import shutil
import subprocess
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional, Set

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from dataset import get_dataset
from models import DeepMLP
from live_engine import train_with_live_stream

HOST = "0.0.0.0"
PORT = 8502
HTML_PATH = Path(__file__).parent / "dashboard.html"


class TrainConfig(BaseModel):
    dataset: str = "moons"
    optimizer: str = "Adam"
    lr: float = 0.015
    epochs: int = 40
    use_skip: bool = True
    layers: int = 4
    grid_res: int = 20
    surface_update_interval: int = 4


# --- shared state -----------------------------------------------------------
_loop: Optional[asyncio.AbstractEventLoop] = None
_broadcast_q: Optional[asyncio.Queue] = None
_clients: Set[asyncio.Queue] = set()

_stop_event = threading.Event()
_worker: Optional[threading.Thread] = None
_running = False
_pending_cfg: Optional[TrainConfig] = None
_state_lock = threading.Lock()


def _emit(payload: dict) -> None:
    """Thread-safe push of a payload to the broadcast queue."""
    if _broadcast_q is not None and _loop is not None:
        fut = asyncio.run_coroutine_threadsafe(_broadcast_q.put(payload), _loop)
        try:
            fut.result(timeout=1.0)
        except Exception:
            pass


def _snapshot_to_json(s: dict) -> dict:
    return {
        "event": "snapshot",
        "epoch": s["epoch"],
        "total_epochs": s["total_epochs"],
        "train_loss": float(s["train_loss"]),
        "test_loss": float(s["test_loss"]),
        "test_acc": float(s["test_acc"]),
        "train_acc": float(s["train_acc"]),
        "epochs_history": list(s["epochs_history"]),
        "losses_history": list(s["losses_history"]),
        "accuracies_history": list(s["accuracies_history"]),
        "train_losses_history": list(s["train_losses_history"]),
        "train_accuracies_history": list(s["train_accuracies_history"]),
        "traj_x": s["traj_coords_2d"][:, 0].tolist(),
        "traj_y": s["traj_coords_2d"][:, 1].tolist(),
        "x_range": s["x_range"].tolist(),
        "y_range": s["y_range"].tolist(),
        "loss_grid": s["loss_grid"].tolist(),
        "loss_grid_train": s["loss_grid_train"].tolist(),
        "status": s["status"],
    }


def _start_worker(cfg: TrainConfig) -> None:
    global _worker
    _worker = threading.Thread(target=_run_training, args=(cfg,), daemon=True)
    _worker.start()


def _run_training(cfg: TrainConfig) -> None:
    global _running
    try:
        _emit({"event": "started", "config": cfg.model_dump()})
        X_train, y_train, X_test, y_test = get_dataset(
            cfg.dataset, n_samples=800, noise=0.2, random_state=42
        )
        model = DeepMLP(
            input_dim=2,
            hidden_dim=32,
            num_layers=cfg.layers,
            num_classes=2,
            use_skip=cfg.use_skip,
        )
        stream = train_with_live_stream(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            optimizer_name=cfg.optimizer.lower(),
            lr=cfg.lr,
            epochs=cfg.epochs,
            grid_resolution=cfg.grid_res,
            surface_update_interval=cfg.surface_update_interval,
        )
        for snap in stream:
            if _stop_event.is_set():
                break
            _emit(_snapshot_to_json(snap))
        else:
            _emit({"event": "finished"})
    except Exception as exc:  # noqa: BLE001
        _emit({"event": "error", "message": repr(exc)})
    finally:
        with _state_lock:
            _running = False
            next_cfg = _pending_cfg
            _pending_cfg = None
        if next_cfg is not None:
            _start_worker(next_cfg)


# --- lifespan ---------------------------------------------------------------
@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _loop, _broadcast_q
    _loop = asyncio.get_running_loop()
    _broadcast_q = asyncio.Queue()

    async def relay():
        while True:
            msg = await _broadcast_q.get()
            for q in list(_clients):
                try:
                    q.put_nowait(msg)
                except asyncio.QueueFull:
                    pass

    relay_task = asyncio.create_task(relay())
    yield
    relay_task.cancel()
    _stop_event.set()


def start_cloudflared(port: int) -> Optional[subprocess.Popen]:
    """
    Launch a quick cloudflared tunnel in front of the local dashboard and print
    the assigned public URL as soon as it is created. Returns the process so the
    caller can terminate it on shutdown.
    """
    binary = shutil.which("cloudflared")
    if binary is None:
        print("⚠️  cloudflared not found on PATH — skipping tunnel. (install: "
              "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)")
        return None
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://localhost:{port}"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    _URL_RE = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")

    def _reader(stream):
        try:
            for line in stream:
                m = _URL_RE.search(line)
                if m:
                    print(f"\n  🌐 Public URL: {m.group(0)}\n", flush=True)
                    return
        except ValueError:
            pass

    for stream in (proc.stdout, proc.stderr):
        threading.Thread(target=_reader, args=(stream,), daemon=True).start()
    print(f"⏳ Starting cloudflared tunnel → http://localhost:{port} …", flush=True)
    return proc


app = FastAPI(title="Live Loss Landscape Monitor", lifespan=lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(HTML_PATH)


@app.post("/start")
async def start(cfg: TrainConfig) -> JSONResponse:
    global _running
    with _state_lock:
        if _running:
            _pending_cfg = cfg
            _stop_event.set()
            return JSONResponse({"status": "queued"})
        _running = True
        _stop_event.clear()
    _start_worker(cfg)
    return JSONResponse({"status": "started"})


@app.post("/stop")
async def stop() -> JSONResponse:
    global _pending_cfg
    with _state_lock:
        _pending_cfg = None
        _stop_event.set()
    return JSONResponse({"status": "stopped"})


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()
    client_q: asyncio.Queue = asyncio.Queue(maxsize=200)
    _clients.add(client_q)
    await websocket.send_json({"event": "connected"})
    try:
        while True:
            msg = await client_q.get()
            await websocket.send_json(msg)
    except (WebSocketDisconnect, RuntimeError):
        pass
    finally:
        _clients.discard(client_q)


if __name__ == "__main__":
    tunnel = None
    if any(a == "cloudflared" or a == "--tunnel" for a in sys.argv[1:]):
        tunnel = start_cloudflared(PORT)
    try:
        uvicorn.run(app, host=HOST, port=PORT, log_level="info")
    finally:
        if tunnel is not None:
            tunnel.terminate()