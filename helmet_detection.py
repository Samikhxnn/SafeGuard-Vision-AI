"""Helmet detection, person-to-helmet association, and 20-frame temporal voting."""

import collections
from typing import Any, Deque, Dict, List, Optional, Tuple
import cv2


class HelmetVoteTracker:
    """Temporal sliding-window voter for helmet compliance per tracked person.

    Waits until `window_size` (default 8) frames are observed for a tracked person
    before classifying them as not wearing a helmet:
      - Observed < 8 frames : status = "checking" (no violation alert triggered)
      - Observed == 8 frames & helmet_hits >= 5 : status = "helmet" (wearing helmet)
      - Observed == 8 frames & helmet_hits < 5  : status = "no_helmet" (violation!)
    """

    def __init__(
        self,
        window_size: int = 8,
        min_helmet_frames: int = 5,
        stale_after_frames: int = 180,
    ) -> None:
        self.window_size = max(1, int(window_size))
        self.min_helmet_frames = max(1, int(min_helmet_frames))
        self.stale_after_frames = max(30, int(stale_after_frames))
        self._frame_counter: int = 0
        self._history: Dict[int, Deque[int]] = {}
        self._last_seen: Dict[int, int] = {}

    def configure(self, window_size: Optional[int] = None, min_helmet_frames: Optional[int] = None) -> None:
        """Update voting window or threshold dynamically."""
        if window_size is not None:
            new_win = max(1, min(120, int(window_size)))
            if new_win != self.window_size:
                self.window_size = new_win
                # Resize existing deques while keeping most recent observations
                self._history = {
                    tid: collections.deque(hist, maxlen=self.window_size)
                    for tid, hist in self._history.items()
                }
        if min_helmet_frames is not None:
            self.min_helmet_frames = max(1, min(self.window_size, int(min_helmet_frames)))

    def reset(self) -> None:
        """Clear all per-track voting histories (e.g., on source switch/restart)."""
        self._frame_counter = 0
        self._history.clear()
        self._last_seen.clear()

    def update(self, tracked_people: List[Dict[str, Any]]) -> Tuple[bool, List[int]]:
        """Update rolling 20-frame windows and classify each person's helmet status."""
        self._frame_counter += 1
        violation_ids: List[int] = []

        for person in tracked_people:
            track_id = int(person.get("track_id", -1))
            raw_helmet = bool(person.get("raw_has_helmet", False))

            if track_id < 0:
                # Untracked fallback: do not emit premature single-frame violations
                person["helmet_status"] = "checking"
                person["has_helmet"] = True
                person["helmet_frames"] = 1 if raw_helmet else 0
                person["observed_frames"] = 1
                person["window_size"] = self.window_size
                continue

            hist = self._history.get(track_id)
            if hist is None:
                hist = collections.deque(maxlen=self.window_size)
                self._history[track_id] = hist

            hist.append(1 if raw_helmet else 0)
            self._last_seen[track_id] = self._frame_counter

            observed = len(hist)
            helmet_hits = sum(hist)
            person["helmet_frames"] = helmet_hits
            person["observed_frames"] = observed
            person["window_size"] = self.window_size

            if observed < self.window_size:
                # Still collecting the initial 20 frames — do NOT alert yet
                person["helmet_status"] = "checking"
                person["has_helmet"] = True
            elif helmet_hits >= self.min_helmet_frames:
                person["helmet_status"] = "helmet"
                person["has_helmet"] = True
            else:
                person["helmet_status"] = "no_helmet"
                person["has_helmet"] = False
                violation_ids.append(track_id)

        # Periodically prune track IDs that left the scene
        if self._frame_counter % 60 == 0 and self._last_seen:
            cutoff = self._frame_counter - self.stale_after_frames
            stale_ids = [tid for tid, last in self._last_seen.items() if last < cutoff]
            for tid in stale_ids:
                self._history.pop(tid, None)
                self._last_seen.pop(tid, None)

        return len(violation_ids) > 0, violation_ids


def _intersection_area(
    box_a: Tuple[float, float, float, float],
    box_b: Tuple[float, float, float, float],
) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    return float((ix2 - ix1) * (iy2 - iy1))


def detect_helmets(
    frame,
    tracked_people: List[Dict[str, Any]],
    model: Any,
    conf: float = 0.35,
    imgsz: int = 640,
    device: Optional[str] = None,
    vote_tracker: Optional[HelmetVoteTracker] = None,
) -> Tuple[List[Dict[str, Any]], bool, List[int]]:
    """Detect safety helmets and evaluate helmet compliance for each tracked person.

    When `vote_tracker` is provided, evaluates helmet presence across a rolling
    8-frame window (requiring >= 5 helmet-present frames to be marked wearing a
    helmet, and suppressing violations until 8 frames have been observed).

    Returns:
        helmets: list of detected helmet dicts {bbox, conf, center}
        has_violation: True if at least one tracked person is confirmed without a helmet
        violation_ids: list of violating track IDs
    """
    helmets: List[Dict[str, Any]] = []
    kwargs: Dict[str, Any] = {
        "conf": conf,
        "imgsz": imgsz,
        "verbose": False,
    }
    if device is not None:
        kwargs["device"] = device

    results = model(frame, **kwargs)

    if len(results) > 0:
        result = results[0]
        if result.boxes is not None:
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                score = float(box.conf[0])
                helmets.append(
                    {
                        "bbox": [x1, y1, x2, y2],
                        "conf": score,
                        "center": ((x1 + x2) / 2.0, (y1 + y2) / 2.0),
                    }
                )

    for person in tracked_people:
        x1, y1, x2, y2 = person["bbox"]
        w = max(1.0, float(x2 - x1))
        h = max(1.0, float(y2 - y1))

        # Expanded head region: tolerates helmet brim above y1 and crouched/close-up heads
        head_region = (
            x1 - 0.12 * w,
            y1 - 0.15 * h,
            x2 + 0.12 * w,
            y1 + 0.35 * h,
        )

        best_helmet_conf: Optional[float] = None

        for hel in helmets:
            hx1, hy1, hx2, hy2 = hel["bbox"]
            mid_x, mid_y = hel["center"]
            hel_area = max(1.0, float((hx2 - hx1) * (hy2 - hy1)))

            center_in_head = (
                head_region[0] <= mid_x <= head_region[2]
                and head_region[1] <= mid_y <= head_region[3]
            )
            overlap_ratio = _intersection_area((hx1, hy1, hx2, hy2), head_region) / hel_area

            if center_in_head or overlap_ratio >= 0.25:
                if best_helmet_conf is None or hel["conf"] > best_helmet_conf:
                    best_helmet_conf = hel["conf"]

        raw_has_helmet = best_helmet_conf is not None
        person["raw_has_helmet"] = raw_has_helmet
        person["helmet_conf"] = best_helmet_conf

    if vote_tracker is not None:
        has_violation, violation_ids = vote_tracker.update(tracked_people)
    else:
        violation_ids = []
        for person in tracked_people:
            raw_ok = bool(person.get("raw_has_helmet", False))
            person["has_helmet"] = raw_ok
            person["helmet_status"] = "helmet" if raw_ok else "no_helmet"
            person["helmet_frames"] = 1 if raw_ok else 0
            person["observed_frames"] = 1
            person["window_size"] = 1
            if not raw_ok:
                violation_ids.append(person["track_id"])
        has_violation = len(violation_ids) > 0

    return helmets, has_violation, violation_ids


def helmet(
    frame,
    tracked_people: List[Dict[str, Any]],
    model: Any,
    conf: float = 0.35,
    draw: bool = True,
    vote_tracker: Optional[HelmetVoteTracker] = None,
) -> Tuple[Any, bool, List[int]]:
    """Backwards-compatible wrapper around detect_helmets."""
    helmets, has_violation, violation_ids = detect_helmets(
        frame, tracked_people, model, conf=conf, vote_tracker=vote_tracker
    )
    if draw:
        for hel in helmets:
            x1, y1, x2, y2 = hel["bbox"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(
                frame,
                f"helmet {hel['conf']:.2f}",
                (x1, max(y1 - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )
        for person in tracked_people:
            if person.get("helmet_status") == "no_helmet":
                x1, y1, x2, y2 = person["bbox"]
                track_id = person["track_id"]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(
                    frame,
                    f"NO HELMET (ID:{track_id})",
                    (x1, min(y2 + 15, frame.shape[0] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                )
    return frame, has_violation, violation_ids