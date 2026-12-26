"""Ship: Local HTTP API serving real Gate 0-3c results and live Augsburg fusion inference."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler

from ai.base.data.pune_ingest import PUNE_RAW_DIR, PUNE_RESULTS_PATH, render_false_color_png
from ai.base.data.sar import linear_to_db, standardize_sar_db
from ai.base.data.wavelengths import normalize_wavelengths
from ai.base.device import get_device
from ai.base.models.fusion import ModalityDropoutFusion

RESULTS_DIR = Path("ai/base/results")
CONSOLE_HTML = Path("ai/base/console/index.html")
ALLOWED_PLOTS = {"salinas_split.png", "cloud_robustness.png"}


class _FusionEngine:
    """Lazy-loaded Augsburg ModalityDropoutFusion inference engine."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._loaded = False
        self.device = torch.device("cpu")
        self.model: ModalityDropoutFusion | None = None
        self.temperature = 1.0
        self.wl_t: torch.Tensor | None = None
        self.X_opt_te: np.ndarray | None = None
        self.X_sar_te: np.ndarray | None = None
        self.y_te: np.ndarray | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            self.device = get_device()
            data_dir = Path("ai/base/data/raw/augsburg/Augsburg")
            hsi = np.asarray(sio.loadmat(data_dir / "augsburg_hsi.mat")["augsburg_hsi"], dtype=np.float32)
            sar = np.asarray(sio.loadmat(data_dir / "augsburg_sar.mat")["augsburg_sar"], dtype=np.float32)
            gt = np.asarray(sio.loadmat(data_dir / "augsburg_gt.mat")["augsburg_gt"], dtype=np.int64)
            idx_mat = sio.loadmat(data_dir / "augsburg_index.mat")
            tr_coords = np.asarray(idx_mat["augsburg_train"], dtype=np.int64)
            te_coords = np.asarray(idx_mat["augsburg_test"], dtype=np.int64)

            sar_db = linear_to_db(np.abs(sar), eps=1e-6, clip_min=-30.0, clip_max=35.0)
            X_tr_opt_all = hsi[tr_coords[:, 0], tr_coords[:, 1]]
            X_tr_sar_all = sar_db[tr_coords[:, 0], tr_coords[:, 1]]
            y_tr_all = gt[tr_coords[:, 0], tr_coords[:, 1]] - 1

            splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
            sub_tr, _ = next(splitter.split(X_tr_opt_all, y_tr_all))

            opt_scaler = StandardScaler()
            opt_scaler.fit(X_tr_opt_all[sub_tr])
            self.X_opt_te = opt_scaler.transform(hsi[te_coords[:, 0], te_coords[:, 1]]).astype(np.float32, copy=False)
            _, self.X_sar_te = standardize_sar_db(X_tr_sar_all[sub_tr], sar_db[te_coords[:, 0], te_coords[:, 1]])
            self.y_te = (gt[te_coords[:, 0], te_coords[:, 1]] - 1).astype(np.int64, copy=False)

            wl_np = normalize_wavelengths(np.linspace(400.0, 2500.0, hsi.shape[2], dtype=np.float32))
            self.wl_t = torch.from_numpy(wl_np).to(self.device)

            ckpt = torch.load("ai/base/checkpoints/fusion_augsburg.pt", map_location=self.device)
            self.temperature = float(ckpt.get("temperature", 1.0))
            model = ModalityDropoutFusion(
                sar_channels=int(sar.shape[2]),
                num_classes=7,
                d_model=64,
                n_heads=4,
                n_layers=2,
            ).to(self.device)
            model.load_state_dict(ckpt["model"])
            model.eval()
            self.model = model
            self._loaded = True

    def infer(self, pixel_idx: int, *, opt_occluded: bool = False, sar_occluded: bool = False) -> dict[str, Any]:
        self._ensure_loaded()
        assert self.model is not None and self.wl_t is not None
        assert self.X_opt_te is not None and self.X_sar_te is not None and self.y_te is not None

        idx = int(max(0, min(pixel_idx, len(self.y_te) - 1)))
        x_opt = torch.from_numpy(self.X_opt_te[idx : idx + 1]).to(self.device)
        x_sar = torch.from_numpy(self.X_sar_te[idx : idx + 1]).to(self.device)
        opt_mask = torch.tensor([not opt_occluded], dtype=torch.bool, device=self.device)
        sar_mask = torch.tensor([not sar_occluded], dtype=torch.bool, device=self.device)

        with torch.no_grad():
            logits = self.model(x_opt, self.wl_t, x_sar, opt_mask=opt_mask, sar_mask=sar_mask)
            probs = torch.softmax(logits / self.temperature, dim=1)[0].cpu().numpy().tolist()

        pred_class = int(np.argmax(probs)) + 1
        true_class = int(self.y_te[idx]) + 1
        return {
            "pixel_idx": idx,
            "n_test": int(len(self.y_te)),
            "opt_occluded": bool(opt_occluded),
            "sar_occluded": bool(sar_occluded),
            "temperature": self.temperature,
            "pred_class": pred_class,
            "true_class": true_class,
            "correct": pred_class == true_class,
            "confidence": float(max(probs)),
            "probabilities": [float(p) for p in probs],
        }


_ENGINE = _FusionEngine()


def load_all_results(results_dir: Path = RESULTS_DIR) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("gate0", "gate1", "gate3a", "gate3c", "baseline"):
        p = results_dir / f"{name}.json"
        if p.is_file():
            out[name] = json.loads(p.read_text(encoding="utf-8"))
    return out


class SentinelHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            body = CONSOLE_HTML.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if self.path == "/api/health":
            self._send_json({"status": "ok", "device": str(get_device())})
            return

        if self.path == "/api/results":
            self._send_json(load_all_results())
            return

        if self.path == "/api/pune":
            if PUNE_RESULTS_PATH.is_file():
                self._send_json(json.loads(PUNE_RESULTS_PATH.read_text(encoding="utf-8")))
            else:
                self._send_json({"error": "pune results not found"}, status=404)
            return

        if self.path.startswith("/api/pune/") and self.path.endswith("/overlay.png"):
            aoi_id = self.path[len("/api/pune/") : -len("/overlay.png")]
            tif_path = PUNE_RAW_DIR / aoi_id / "s2_l2a.tif"
            if "/" not in aoi_id and ".." not in aoi_id and tif_path.is_file():
                body = render_false_color_png(tif_path)
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "pune overlay not found"}, status=404)
            return

        if self.path.startswith("/api/plot/"):
            fname = self.path[len("/api/plot/") :]
            if fname in ALLOWED_PLOTS and (RESULTS_DIR / fname).is_file():
                body = (RESULTS_DIR / fname).read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_json({"error": "plot not found"}, status=404)
            return

        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/infer":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            req = json.loads(raw.decode("utf-8"))
            res = _ENGINE.infer(
                int(req.get("pixel_idx", 0)),
                opt_occluded=bool(req.get("opt_occluded", False)),
                sar_occluded=bool(req.get("sar_occluded", False)),
            )
            self._send_json(res)
            return
        self._send_json({"error": "not found"}, status=404)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


def create_server(host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), SentinelHandler)


def main() -> int:
    srv = create_server("127.0.0.1", 8000)
    print("SentinelFusion Console running at http://127.0.0.1:8000")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
