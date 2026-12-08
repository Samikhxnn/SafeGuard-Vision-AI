"""Zero-dependency multi-threaded HTTP server for SafeGuard Vision AI."""

import json
import mimetypes
import os
import re
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from detector_engine import SafetyDetectorEngine


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".flv", ".wmv", ".ts"}

os.makedirs(UPLOADS_DIR, exist_ok=True)


def _safe_filename(name: str) -> str:
    base = os.path.basename(urllib.parse.unquote(name or "video.mp4"))
    stem, ext = os.path.splitext(base)
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._") or "video"
    ext = ext.lower() if ext.lower() in ALLOWED_VIDEO_EXTS else ".mp4"
    return f"{stem}{ext}"


def _list_uploaded_videos() -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    if not os.path.isdir(UPLOADS_DIR):
        return items
    for fname in os.listdir(UPLOADS_DIR):
        fpath = os.path.join(UPLOADS_DIR, fname)
        if not os.path.isfile(fpath):
            continue
        _, ext = os.path.splitext(fname)
        if ext.lower() not in ALLOWED_VIDEO_EXTS:
            continue
        st = os.stat(fpath)
        items.append(
            {
                "filename": fname,
                "path": fpath,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "modified": int(st.st_mtime),
            }
        )
    items.sort(key=lambda x: x["modified"], reverse=True)
    return items


class SafetyHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_class, engine: SafetyDetectorEngine):
        self.engine = engine
        super().__init__(server_address, handler_class)


class SafetyRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:
        # Suppress noisy per-request access logs; errors are still printed
        return

    @property
    def engine(self) -> SafetyDetectorEngine:
        return self.server.engine  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # Response Helpers
    # ------------------------------------------------------------------
    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        data = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _read_json_body(self) -> Dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _serve_static(self, rel_path: str) -> None:
        rel_path = rel_path.lstrip("/") or "index.html"
        target = os.path.normpath(os.path.join(STATIC_DIR, rel_path))
        if not target.startswith(os.path.abspath(STATIC_DIR)) or not os.path.isfile(target):
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        ctype, _ = mimetypes.guess_type(target)
        ctype = ctype or "application/octet-stream"
        with open(target, "rb") as f:
            data = f.read()

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    # ------------------------------------------------------------------
    # GET Routes
    # ------------------------------------------------------------------
    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._serve_static("index.html")
            return
        if path.startswith("/static/"):
            self._serve_static(path[len("/static/"):])
            return
        if path == "/api/status":
            self._send_json(self.engine.get_status())
            return
        if path == "/api/zones":
            self._send_json({"zones": self.engine.get_zones()})
            return
        if path == "/api/uploads":
            self._send_json({"uploads": _list_uploaded_videos()})
            return
        if path == "/api/snapshot":
            jpg = self.engine.get_latest_jpeg()
            if not jpg:
                self._send_json({"error": "No frame available"}, status=HTTPStatus.NOT_FOUND)
                return
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpg)))
            self.send_header("Content-Disposition", 'attachment; filename="safeguard_snapshot.jpg"')
            self.end_headers()
            self.wfile.write(jpg)
            return
        if path == "/api/stream":
            self._handle_mjpeg_stream()
            return
        if path == "/api/events":
            self._handle_sse_events()
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    # ------------------------------------------------------------------
    # POST Routes
    # ------------------------------------------------------------------
    def do_POST(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        path = parsed.path

        if path == "/api/upload":
            self._handle_video_upload()
            return

        body = self._read_json_body()

        if path == "/api/source/video":
            src = str(body.get("source", "")).strip()
            src_type = str(body.get("source_type", "link")).strip() or "link"
            label = str(body.get("label", "")).strip() or None

            if not src:
                self._send_json({"error": "Video path or URL is required"}, status=HTTPStatus.BAD_REQUEST)
                return

            # Resolve uploaded filename shorthand if inside uploads/
            if src_type == "upload" and not os.path.isabs(src):
                candidate = os.path.join(UPLOADS_DIR, os.path.basename(src))
                if os.path.isfile(candidate):
                    label = label or os.path.basename(src)
                    src = candidate

            ok, msg = self.engine.start_source(src, src_type, label=label or os.path.basename(src) or src)
            self._send_json({"ok": ok, "message": msg, "source": src})
            return

        if path == "/api/source/webcam":
            try:
                cam_idx = int(body.get("camera_index", 0))
            except (TypeError, ValueError):
                cam_idx = 0
            ok, msg = self.engine.start_source(cam_idx, "webcam", label=f"Webcam #{cam_idx}")
            self._send_json({"ok": ok, "message": msg, "camera_index": cam_idx})
            return

        if path == "/api/control":
            action = str(body.get("action", "")).lower().strip()
            if action == "pause":
                self.engine.pause()
            elif action == "resume":
                self.engine.resume()
            elif action == "stop":
                self.engine.stop()
            elif action == "restart":
                self.engine.restart()
            else:
                self._send_json({"error": f"Unknown control action: {action}"}, status=HTTPStatus.BAD_REQUEST)
                return
            self._send_json({"ok": True, "action": action, "status": self.engine.get_status()["status"]})
            return

        if path == "/api/config":
            cfg = self.engine.update_config(body)
            self._send_json({"ok": True, "config": cfg})
            return

        if path == "/api/grab_frame":
            src = body.get("source")
            if isinstance(src, str) and src.startswith("upload:"):
                fname = os.path.basename(src.split(":", 1)[1])
                src = os.path.join(UPLOADS_DIR, fname)
            ok, result = self.engine.grab_reference_frame(src)
            status = HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST
            self._send_json(result, status=status)
            return

        if path == "/api/zones":
            zones = body.get("zones", [])
            saved = self.engine.set_zones(zones, persist=True)
            self._send_json({"ok": True, "zones": saved})
            return

        if path == "/api/alerts/clear":
            self.engine.clear_alerts()
            self._send_json({"ok": True})
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    # ------------------------------------------------------------------
    # Streaming & Upload Handlers
    # ------------------------------------------------------------------
    def _handle_video_upload(self) -> None:
        raw_name = self.headers.get("X-Filename", "uploaded_video.mp4")
        safe_name = _safe_filename(raw_name)
        length = int(self.headers.get("Content-Length", "0") or "0")

        if length <= 0:
            self._send_json({"error": "Empty upload body"}, status=HTTPStatus.BAD_REQUEST)
            return

        dest_path = os.path.join(UPLOADS_DIR, safe_name)
        # Avoid overwriting an actively read file by appending a timestamp if needed
        if os.path.exists(dest_path):
            stem, ext = os.path.splitext(safe_name)
            safe_name = f"{stem}_{int(time.time())}{ext}"
            dest_path = os.path.join(UPLOADS_DIR, safe_name)

        bytes_left = length
        chunk_size = 64 * 1024
        try:
            with open(dest_path, "wb") as out_f:
                while bytes_left > 0:
                    chunk = self.rfile.read(min(chunk_size, bytes_left))
                    if not chunk:
                        break
                    out_f.write(chunk)
                    bytes_left -= len(chunk)
        except Exception as exc:
            if os.path.exists(dest_path):
                try:
                    os.remove(dest_path)
                except OSError:
                    pass
            self._send_json({"error": f"Upload failed: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        self._send_json(
            {
                "ok": True,
                "filename": safe_name,
                "path": dest_path,
                "size_mb": round(os.path.getsize(dest_path) / (1024 * 1024), 2),
                "uploads": _list_uploaded_videos(),
            }
        )

    def _handle_mjpeg_stream(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        last_seq = -1
        try:
            while True:
                jpg, seq = self.engine.wait_for_frame(last_seq, timeout=0.6)
                if jpg is not None and seq != last_seq:
                    last_seq = seq
                    header = (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode("ascii")
                    )
                    self.wfile.write(header)
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                else:
                    # Keep connection alive check
                    time.sleep(0.05)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def _handle_sse_events(self) -> None:
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()

        try:
            while True:
                payload = json.dumps(self.engine.get_status())
                msg = f"data: {payload}\n\n".encode("utf-8")
                self.wfile.write(msg)
                self.wfile.flush()
                time.sleep(0.12)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass


def create_server(host: str, port: int, engine: SafetyDetectorEngine) -> SafetyHTTPServer:
    return SafetyHTTPServer((host, port), SafetyRequestHandler, engine)
