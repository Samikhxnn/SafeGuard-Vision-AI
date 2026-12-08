"""Threaded AI safety detection engine for video files, links/RTSP, and webcams."""

import base64
import collections
import datetime
import os
import threading
import time
from typing import Any, Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from danger_zone import check_danger_zones, load_zones, sanitize_zones, save_zones
from helmet_detection import HelmetVoteTracker, detect_helmets
from human_detection import detect_humans, reset_tracker
from renderer import render_frame


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HUMAN_MODEL_PATH = os.path.join(BASE_DIR, "yolo11n.pt")
HELMET_MODEL_PATH = os.path.join(BASE_DIR, "utils", "helmet.pt")
MAX_FRAME_WIDTH = 1280


def resize_keep_aspect(frame: np.ndarray, max_width: int = MAX_FRAME_WIDTH) -> np.ndarray:
    """Resize a frame only if wider than max_width, strictly preserving aspect ratio."""
    h, w = frame.shape[:2]
    if w <= max_width or w == 0:
        return frame
    scale = max_width / float(w)
    new_w = max_width
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


class SafetyDetectorEngine:
    """Manages YOLO models, video capture, FPS pacing, danger zones, and telemetry."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()

        # Models & compute device
        self._device: str = "cuda:0" if torch.cuda.is_available() else "cpu"
        self._device_name: str = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        )
        self._human_model: Optional[YOLO] = None
        self._helmet_model: Optional[YOLO] = None
        self._models_ready = threading.Event()
        self._model_error: Optional[str] = None

        # Source & worker thread state
        self._worker_thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._restart_flag = False
        self._active_source: Any = None
        self._source_type: str = "none"   # none | upload | webcam | link
        self._source_label: str = "No Source Selected"
        self._status: str = "idle"        # idle | loading | running | paused | error
        self._error_message: str = ""

        # User-configurable parameters
        self._config: Dict[str, Any] = {
            "target_fps": 25.0,       # 0 = Unlimited, 1..60 = capped FPS
            "human_conf": 0.35,
            "helmet_conf": 0.35,
            "helmet_window_frames": 8,
            "helmet_min_frames": 5,
            "loop_video": True,
            "show_hud": True,
            "show_helmets": True,
        }
        self._helmet_voter = HelmetVoteTracker(
            window_size=self._config["helmet_window_frames"],
            min_helmet_frames=self._config["helmet_min_frames"],
        )

        # Danger zones
        self._zones: List[Dict[str, Any]] = load_zones()

        # Live frame cache
        self._latest_raw_frame: Optional[np.ndarray] = None
        self._latest_tracked: List[Dict[str, Any]] = []
        self._latest_helmets: List[Dict[str, Any]] = []
        self._latest_zone_breaches: Dict[str, List[int]] = {}
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq: int = 0
        self._frame_size: Tuple[int, int] = (0, 0)

        # Telemetry & alert state
        self._fps_timestamps: Deque[float] = collections.deque(maxlen=20)
        self._live_fps: float = 0.0
        self._source_fps: float = 0.0
        self._inference_ms: float = 0.0
        self._frame_index: int = 0
        self._total_frames: int = 0

        self._people_count: int = 0
        self._helmet_count: int = 0
        self._checking_count: int = 0
        self._no_helmet_count: int = 0
        self._danger_breach_count: int = 0

        self._helmet_alert: bool = False
        self._helmet_violation_ids: List[int] = []
        self._danger_alert: bool = False
        self._danger_breach_ids: List[int] = []
        self._breached_zones: List[str] = []

        # Incident history log with per-key debounce
        self._recent_alerts: Deque[Dict[str, Any]] = collections.deque(maxlen=60)
        self._alert_cooldowns: Dict[str, float] = {}
        self._alert_counter: int = 0
        self._total_helmet_events: int = 0
        self._total_danger_events: int = 0

        # Preload models asynchronously at startup
        threading.Thread(target=self._load_models, daemon=True).start()

    def _load_models(self) -> None:
        try:
            human_model = YOLO(HUMAN_MODEL_PATH)
            helmet_model = YOLO(HELMET_MODEL_PATH, task="detect")
            # Warmup on tiny dummy tensor for instant first-frame response
            dummy = np.zeros((320, 320, 3), dtype=np.uint8)
            human_model(dummy, verbose=False, device=self._device)
            helmet_model(dummy, verbose=False, device=self._device)
            with self._lock:
                self._human_model = human_model
                self._helmet_model = helmet_model
        except Exception as exc:
            with self._lock:
                self._model_error = str(exc)
        finally:
            self._models_ready.set()

    # ------------------------------------------------------------------
    # Configuration & Danger Zones
    # ------------------------------------------------------------------
    def get_config(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._config)

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if "target_fps" in updates:
                val = float(updates["target_fps"])
                self._config["target_fps"] = 0.0 if val <= 0 else max(1.0, min(60.0, val))
            if "human_conf" in updates:
                self._config["human_conf"] = max(0.05, min(0.95, float(updates["human_conf"])))
            if "helmet_conf" in updates:
                self._config["helmet_conf"] = max(0.05, min(0.95, float(updates["helmet_conf"])))
            if "helmet_window_frames" in updates:
                win = max(1, min(120, int(updates["helmet_window_frames"])))
                self._config["helmet_window_frames"] = win
                if self._config["helmet_min_frames"] > win:
                    self._config["helmet_min_frames"] = win
                self._helmet_voter.configure(
                    window_size=self._config["helmet_window_frames"],
                    min_helmet_frames=self._config["helmet_min_frames"],
                )
            if "helmet_min_frames" in updates:
                min_f = max(1, min(self._config["helmet_window_frames"], int(updates["helmet_min_frames"])))
                self._config["helmet_min_frames"] = min_f
                self._helmet_voter.configure(min_helmet_frames=min_f)
            if "loop_video" in updates:
                self._config["loop_video"] = bool(updates["loop_video"])
            if "show_hud" in updates:
                self._config["show_hud"] = bool(updates["show_hud"])
            if "show_helmets" in updates:
                self._config["show_helmets"] = bool(updates["show_helmets"])
            cfg = dict(self._config)

        self._rerender_if_paused()
        return cfg

    def get_zones(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(z) for z in self._zones]

    def set_zones(self, raw_zones: Any, persist: bool = True) -> List[Dict[str, Any]]:
        cleaned = save_zones(raw_zones) if persist else sanitize_zones(raw_zones)
        with self._lock:
            self._zones = cleaned
        self._rerender_if_paused()
        return self.get_zones()

    def clear_alerts(self) -> None:
        with self._lock:
            self._recent_alerts.clear()
            self._alert_cooldowns.clear()
            self._total_helmet_events = 0
            self._total_danger_events = 0

    def _rerender_if_paused(self) -> None:
        """Re-evaluate danger zones and re-render immediately when paused."""
        with self._lock:
            if self._status != "paused" or self._latest_raw_frame is None:
                return
            frame = self._latest_raw_frame.copy()
            tracked = [dict(p) for p in self._latest_tracked]
            helmets = list(self._latest_helmets)
            zones = list(self._zones)
            cfg = dict(self._config)
            live_fps = self._live_fps

        h, w = frame.shape[:2]
        has_danger, breach_ids, breached_names, zone_breaches = check_danger_zones(
            tracked, zones, w, h
        )
        annotated = render_frame(
            frame,
            tracked,
            helmets,
            zones,
            zone_breaches,
            live_fps=live_fps,
            show_hud=cfg["show_hud"],
            show_helmets=cfg["show_helmets"],
        )
        ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 84])
        if ok:
            with self._lock:
                self._latest_zone_breaches = zone_breaches
                self._danger_alert = has_danger
                self._danger_breach_ids = breach_ids
                self._breached_zones = breached_names
                self._danger_breach_count = len(breach_ids)
                self._latest_jpeg = buf.tobytes()
                self._frame_seq += 1
            with self._frame_cond:
                self._frame_cond.notify_all()

    # ------------------------------------------------------------------
    # Source Control (Video File / Link / Webcam)
    # ------------------------------------------------------------------
    def start_source(
        self,
        source: Any,
        source_type: str,
        label: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """Stop any running stream and launch detection on the new source."""
        self.stop()

        with self._lock:
            self._active_source = source
            self._source_type = source_type
            self._source_label = label or str(source)
            self._status = "loading"
            self._error_message = ""
            self._fps_timestamps.clear()
            self._live_fps = 0.0
            self._source_fps = 0.0
            self._inference_ms = 0.0
            self._frame_index = 0
            self._total_frames = 0
            self._restart_flag = False
            self._stop_event.clear()
            self._pause_event.clear()

        self._worker_thread = threading.Thread(
            target=self._run_loop,
            args=(source, source_type),
            daemon=True,
        )
        self._worker_thread.start()
        return True, "Stream started"

    def stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()
        thread = self._worker_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)
        self._worker_thread = None

        with self._lock:
            self._status = "idle"
            self._live_fps = 0.0
            self._inference_ms = 0.0
            self._people_count = 0
            self._helmet_count = 0
            self._checking_count = 0
            self._no_helmet_count = 0
            self._danger_breach_count = 0
            self._helmet_voter.reset()
            self._helmet_alert = False
            self._helmet_violation_ids = []
            self._danger_alert = False
            self._danger_breach_ids = []
            self._breached_zones = []
            self._latest_zone_breaches = {}

    def pause(self) -> None:
        with self._lock:
            if self._status == "running":
                self._pause_event.set()
                self._status = "paused"

    def resume(self) -> None:
        with self._lock:
            if self._status == "paused":
                self._pause_event.clear()
                self._status = "running"

    def restart(self) -> bool:
        with self._lock:
            if self._active_source is None:
                return False
            if self._status in ("running", "paused"):
                self._restart_flag = True
                self._pause_event.clear()
                self._status = "running"
                return True
            src = self._active_source
            stype = self._source_type
            label = self._source_label
        self.start_source(src, stype, label)
        return True

    def shutdown(self) -> None:
        self.stop()

    # ------------------------------------------------------------------
    # Reference Frame Grabbing (For Danger Zone Selection UI)
    # ------------------------------------------------------------------
    def grab_reference_frame(self, source: Optional[str] = None) -> Tuple[bool, Dict[str, Any]]:
        """Grab one clean frame from a video link/path, webcam, or active stream."""
        # 1. Use current live stream's raw unannotated frame if requested or matching webcam
        use_current = (source is None) or (str(source).strip() in ("", "current"))
        if not use_current and isinstance(source, str) and source.startswith("webcam:"):
            try:
                cam_idx = int(source.split(":", 1)[1])
            except ValueError:
                cam_idx = 0
            with self._lock:
                if (
                    self._source_type == "webcam"
                    and self._active_source == cam_idx
                    and self._latest_raw_frame is not None
                ):
                    use_current = True

        if use_current:
            with self._lock:
                raw = None if self._latest_raw_frame is None else self._latest_raw_frame.copy()
                src_label = self._source_label
            if raw is not None:
                return self._encode_reference(raw, src_label)
            if source is None or str(source).strip() in ("", "current"):
                return False, {
                    "error": "No active video frame yet. Enter a video link/path or start a video/webcam first."
                }

        # 2. Open the provided link / file path / webcam index directly
        src_val: Any = str(source).strip()
        if src_val.startswith("webcam:"):
            try:
                src_val = int(src_val.split(":", 1)[1])
            except ValueError:
                src_val = 0
        elif src_val.isdigit():
            src_val = int(src_val)

        cap = cv2.VideoCapture(src_val)
        if not cap.isOpened():
            return False, {
                "error": f"Unable to open video source: {source}. Check the path, URL, or camera permissions."
            }

        best_frame: Optional[np.ndarray] = None
        try:
            # Read up to 6 frames to skip initial all-black fade-in frames if present
            for _ in range(6):
                ret, frm = cap.read()
                if not ret or frm is None:
                    break
                best_frame = frm
                if float(np.mean(frm)) > 8.0:
                    break
        finally:
            cap.release()

        if best_frame is None:
            return False, {"error": f"Could not read a frame from source: {source}"}

        resized = resize_keep_aspect(best_frame)
        return self._encode_reference(resized, str(source))

    @staticmethod
    def _encode_reference(frame: np.ndarray, label: str) -> Tuple[bool, Dict[str, Any]]:
        h, w = frame.shape[:2]
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return False, {"error": "Failed to encode preview frame"}
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return True, {
            "image": f"data:image/jpeg;base64,{b64}",
            "width": w,
            "height": h,
            "source": label,
        }

    # ------------------------------------------------------------------
    # Frame Streaming & Telemetry Snapshot
    # ------------------------------------------------------------------
    def wait_for_frame(self, last_seq: int, timeout: float = 0.5) -> Tuple[Optional[bytes], int]:
        with self._frame_cond:
            if self._frame_seq == last_seq:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_jpeg, self._frame_seq

    def get_latest_jpeg(self) -> Optional[bytes]:
        with self._lock:
            return self._latest_jpeg

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "status": self._status,
                "error_message": self._error_message,
                "models_ready": self._models_ready.is_set() and self._model_error is None,
                "model_error": self._model_error,
                "device": self._device,
                "device_name": self._device_name,
                "source_type": self._source_type,
                "source_label": self._source_label,
                "frame_size": {"width": self._frame_size[0], "height": self._frame_size[1]},
                "frame_index": self._frame_index,
                "total_frames": self._total_frames,
                "live_fps": round(self._live_fps, 1),
                "source_fps": round(self._source_fps, 1),
                "inference_ms": round(self._inference_ms, 1),
                "people_count": self._people_count,
                "helmet_count": self._helmet_count,
                "checking_count": self._checking_count,
                "no_helmet_count": self._no_helmet_count,
                "danger_breach_count": self._danger_breach_count,
                "helmet_alert": self._helmet_alert,
                "helmet_violation_ids": list(self._helmet_violation_ids),
                "danger_alert": self._danger_alert,
                "danger_breach_ids": list(self._danger_breach_ids),
                "breached_zones": list(self._breached_zones),
                "total_helmet_events": self._total_helmet_events,
                "total_danger_events": self._total_danger_events,
                "recent_alerts": list(self._recent_alerts),
                "config": dict(self._config),
                "zones": [dict(z) for z in self._zones],
            }

    # ------------------------------------------------------------------
    # Core Inference Worker Loop
    # ------------------------------------------------------------------
    def _record_alerts(
        self,
        violation_ids: List[int],
        breach_ids: List[int],
        breached_zones: List[str],
    ) -> None:
        now = time.time()
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        cooldown = 4.0

        for tid in violation_ids:
            key = f"helmet:{tid}"
            if now - self._alert_cooldowns.get(key, 0.0) >= cooldown:
                self._alert_cooldowns[key] = now
                self._alert_counter += 1
                self._total_helmet_events += 1
                id_txt = f"Track ID #{tid}" if tid >= 0 else "Unidentified Person"
                self._recent_alerts.appendleft(
                    {
                        "id": self._alert_counter,
                        "type": "helmet",
                        "severity": "warning",
                        "title": "Human Without Helmet",
                        "message": f"{id_txt} detected without a safety helmet",
                        "track_id": tid,
                        "timestamp": ts,
                    }
                )

        if breach_ids:
            zone_label = ", ".join(breached_zones) if breached_zones else "Danger Zone"
            for tid in breach_ids:
                key = f"danger:{tid}:{zone_label}"
                if now - self._alert_cooldowns.get(key, 0.0) >= cooldown:
                    self._alert_cooldowns[key] = now
                    self._alert_counter += 1
                    self._total_danger_events += 1
                    id_txt = f"Track ID #{tid}" if tid >= 0 else "Person"
                    self._recent_alerts.appendleft(
                        {
                            "id": self._alert_counter,
                            "type": "danger",
                            "severity": "critical",
                            "title": "Danger Zone Breach",
                            "message": f"{id_txt} entered {zone_label}",
                            "track_id": tid,
                            "zone": zone_label,
                            "timestamp": ts,
                        }
                    )

    def _run_loop(self, source: Any, source_type: str) -> None:
        # Ensure models are loaded
        self._models_ready.wait()
        with self._lock:
            if self._model_error is not None or self._human_model is None or self._helmet_model is None:
                self._status = "error"
                self._error_message = f"Model loading failed: {self._model_error}"
                return
            human_model = self._human_model
            helmet_model = self._helmet_model

        reset_tracker(human_model)
        with self._lock:
            self._helmet_voter.reset()

        cap = cv2.VideoCapture(source)
        if source_type == "webcam":
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not cap.isOpened():
            with self._lock:
                self._status = "error"
                self._error_message = f"Failed to open source: {self._source_label}"
            return

        src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if src_fps <= 0.1 or src_fps > 240.0:
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if source_type == "webcam" or total_frames < 0:
            total_frames = 0

        with self._lock:
            self._source_fps = src_fps
            self._total_frames = total_frames
            self._status = "running"
            self._error_message = ""

        try:
            while not self._stop_event.is_set():
                # Handle restart request
                with self._lock:
                    should_restart = self._restart_flag
                    self._restart_flag = False
                if should_restart:
                    if source_type != "webcam":
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    reset_tracker(human_model)
                    with self._lock:
                        self._helmet_voter.reset()
                        self._frame_index = 0
                        self._fps_timestamps.clear()

                # Handle pause
                if self._pause_event.is_set():
                    time.sleep(0.05)
                    continue

                loop_start = time.perf_counter()

                ret, frame = cap.read()
                if not ret or frame is None:
                    with self._lock:
                        loop_enabled = self._config["loop_video"]
                    if source_type != "webcam" and loop_enabled and total_frames > 1:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        reset_tracker(human_model)
                        with self._lock:
                            self._helmet_voter.reset()
                            self._frame_index = 0
                        continue
                    elif source_type == "webcam":
                        # Brief retry on dropped webcam frame
                        time.sleep(0.05)
                        continue
                    else:
                        with self._lock:
                            self._status = "idle"
                            self._live_fps = 0.0
                        break

                frame = resize_keep_aspect(frame)
                h, w = frame.shape[:2]

                with self._lock:
                    cfg = dict(self._config)
                    zones = list(self._zones)

                # Inference
                inf_start = time.perf_counter()
                tracked_people = detect_humans(
                    frame,
                    human_model,
                    conf=cfg["human_conf"],
                    device=self._device,
                )
                helmets, has_helmet_violation, violation_ids = detect_helmets(
                    frame,
                    tracked_people,
                    helmet_model,
                    conf=cfg["helmet_conf"],
                    device=self._device,
                    vote_tracker=self._helmet_voter,
                )
                has_danger_breach, breach_ids, breached_zones, zone_breaches = (
                    check_danger_zones(tracked_people, zones, w, h)
                )
                inference_ms = (time.perf_counter() - inf_start) * 1000.0

                # Compute live FPS before drawing HUD
                now_ts = time.perf_counter()
                with self._lock:
                    self._fps_timestamps.append(now_ts)
                    if len(self._fps_timestamps) >= 2:
                        dt = self._fps_timestamps[-1] - self._fps_timestamps[0]
                        live_fps = (len(self._fps_timestamps) - 1) / dt if dt > 0 else 0.0
                    else:
                        live_fps = 1000.0 / max(1.0, inference_ms)

                annotated = render_frame(
                    frame,
                    tracked_people,
                    helmets,
                    zones,
                    zone_breaches,
                    live_fps=live_fps,
                    show_hud=cfg["show_hud"],
                    show_helmets=cfg["show_helmets"],
                )

                ok, jpg_buf = cv2.imencode(
                    ".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                )

                confirmed_helmet_cnt = sum(
                    1 for p in tracked_people if p.get("helmet_status") == "helmet"
                )
                checking_cnt = sum(
                    1 for p in tracked_people if p.get("helmet_status") == "checking"
                )

                with self._lock:
                    self._latest_raw_frame = frame
                    self._latest_tracked = tracked_people
                    self._latest_helmets = helmets
                    self._latest_zone_breaches = zone_breaches
                    self._frame_size = (w, h)
                    self._frame_index += 1
                    self._live_fps = live_fps
                    self._inference_ms = inference_ms
                    self._people_count = len(tracked_people)
                    self._helmet_count = confirmed_helmet_cnt
                    self._checking_count = checking_cnt
                    self._no_helmet_count = len(violation_ids)
                    self._danger_breach_count = len(breach_ids)
                    self._helmet_alert = has_helmet_violation
                    self._helmet_violation_ids = violation_ids
                    self._danger_alert = has_danger_breach
                    self._danger_breach_ids = breach_ids
                    self._breached_zones = breached_zones
                    self._record_alerts(violation_ids, breach_ids, breached_zones)

                    if ok:
                        self._latest_jpeg = jpg_buf.tobytes()
                        self._frame_seq += 1

                if ok:
                    with self._frame_cond:
                        self._frame_cond.notify_all()

                # Interruptible FPS pacing (bar to adjust FPS if FPS is fast)
                while not self._stop_event.is_set() and not self._pause_event.is_set():
                    with self._lock:
                        target_fps = self._config["target_fps"]
                    if target_fps <= 0.0:
                        break
                    min_interval = 1.0 / target_fps
                    elapsed = time.perf_counter() - loop_start
                    remaining = min_interval - elapsed
                    if remaining <= 0.001:
                        break
                    time.sleep(min(remaining, 0.02))
        except Exception as exc:
            with self._lock:
                self._status = "error"
                self._error_message = f"Processing error: {exc}"
        finally:
            cap.release()
