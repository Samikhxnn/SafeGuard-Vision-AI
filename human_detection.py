"""Human detection and ByteTrack multi-object tracking using YOLO."""

from typing import Any, Dict, List, Optional, Tuple
import cv2


def reset_tracker(model: Any) -> None:
    """Safely reset Ultralytics tracker state when switching video sources."""
    predictor = getattr(model, "predictor", None)
    if predictor is not None and hasattr(predictor, "trackers"):
        try:
            for tracker in predictor.trackers:
                if hasattr(tracker, "reset"):
                    tracker.reset()
        except Exception:
            pass
    # Reset predictor so a fresh tracker initializes cleanly on the next source
    if hasattr(model, "predictor"):
        model.predictor = None


def detect_humans(
    frame,
    model: Any,
    conf: float = 0.35,
    imgsz: int = 640,
    device: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Detect and track humans (COCO class 0) in a frame.

    Returns a list of tracked person dictionaries without mutating the frame.
    """
    tracked_people: List[Dict[str, Any]] = []
    kwargs: Dict[str, Any] = {
        "classes": [0],
        "persist": True,
        "conf": conf,
        "imgsz": imgsz,
        "verbose": False,
    }
    if device is not None:
        kwargs["device"] = device

    results = model.track(frame, **kwargs)

    if len(results) > 0:
        result = results[0]
        if result.boxes is not None:
            h_img, w_img = frame.shape[:2]
            for idx, box in enumerate(result.boxes):
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                x1 = max(0, min(x1, w_img - 1))
                y1 = max(0, min(y1, h_img - 1))
                x2 = max(0, min(x2, w_img - 1))
                y2 = max(0, min(y2, h_img - 1))
                if x2 <= x1 or y2 <= y1:
                    continue

                score = float(box.conf[0])
                track_id = int(box.id[0]) if box.id is not None else -(idx + 1)
                foot_x = int((x1 + x2) / 2)
                foot_y = y2

                tracked_people.append(
                    {
                        "track_id": track_id,
                        "bbox": [x1, y1, x2, y2],
                        "conf": score,
                        "foot_point": (foot_x, foot_y),
                        "has_helmet": True,
                        "helmet_conf": None,
                        "in_danger_zone": False,
                        "danger_zones": [],
                    }
                )

    return tracked_people


def human_detection(
    frame,
    model: Any,
    conf: float = 0.35,
    draw: bool = True,
) -> Tuple[Any, List[Dict[str, Any]]]:
    """Backwards-compatible wrapper around detect_humans."""
    tracked_people = detect_humans(frame, model, conf=conf)
    if draw:
        for person in tracked_people:
            x1, y1, x2, y2 = person["bbox"]
            track_id = person["track_id"]
            score = person["conf"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                frame,
                f"ID:{track_id} conf:{score:.2f}",
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                1,
            )
    return frame, tracked_people
