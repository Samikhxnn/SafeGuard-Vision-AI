"""Danger zone management, persistence, and geometric intrusion detection."""

import json
import os
import uuid
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


DEFAULT_ZONES_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "config", "zones.json"
)


def sanitize_zones(raw_zones: Any) -> List[Dict[str, Any]]:
    """Validate and normalize danger zone definitions.

    Each zone uses normalized [0.0, 1.0] coordinates so it scales cleanly
    across any video resolution or preview canvas size.
    """
    if not isinstance(raw_zones, list):
        return []

    cleaned: List[Dict[str, Any]] = []
    for idx, z in enumerate(raw_zones):
        if not isinstance(z, dict):
            continue
        raw_pts = z.get("points", [])
        if not isinstance(raw_pts, list) or len(raw_pts) < 3:
            continue

        pts: List[List[float]] = []
        for p in raw_pts:
            if isinstance(p, (list, tuple)) and len(p) >= 2:
                try:
                    nx = float(p[0])
                    ny = float(p[1])
                except (TypeError, ValueError):
                    continue
                nx = max(0.0, min(1.0, nx))
                ny = max(0.0, min(1.0, ny))
                pts.append([round(nx, 5), round(ny, 5)])

        if len(pts) < 3:
            continue

        zone_id = str(z.get("id") or f"zone-{uuid.uuid4().hex[:8]}")
        name = str(z.get("name") or f"Danger Zone {idx + 1}").strip()[:48]
        enabled = bool(z.get("enabled", True))
        color = str(z.get("color") or "#ef4444").strip()
        if not color.startswith("#") or len(color) != 7:
            color = "#ef4444"

        cleaned.append(
            {
                "id": zone_id,
                "name": name or f"Danger Zone {idx + 1}",
                "points": pts,
                "enabled": enabled,
                "color": color,
            }
        )

    return cleaned


def load_zones(path: str = DEFAULT_ZONES_PATH) -> List[Dict[str, Any]]:
    """Load persisted danger zones from disk."""
    if not os.path.exists(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return sanitize_zones(data)
    except Exception:
        return []


def save_zones(zones: List[Dict[str, Any]], path: str = DEFAULT_ZONES_PATH) -> List[Dict[str, Any]]:
    """Persist validated danger zones to disk."""
    cleaned = sanitize_zones(zones)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, indent=2)
    return cleaned


def zone_to_pixel_polygon(zone: Dict[str, Any], frame_w: int, frame_h: int) -> np.ndarray:
    """Convert normalized zone points into an OpenCV int32 polygon."""
    pts = [
        [int(round(px * frame_w)), int(round(py * frame_h))]
        for px, py in zone["points"]
    ]
    return np.array(pts, dtype=np.int32)


def check_danger_zones(
    tracked_people: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    frame_w: int,
    frame_h: int,
) -> Tuple[bool, List[int], List[str], Dict[str, List[int]]]:
    """Check whether any tracked humans have entered an active danger zone.

    Uses multiple anchor points along the person's base/feet plus the torso center
    so detection works accurately for both angled CCTV views and overhead cameras.

    Returns:
        has_breach: True if any person is inside an enabled danger zone
        breach_ids: unique list of violating track IDs
        breached_zone_names: unique list of breached zone names
        zone_breaches: mapping of zone_id -> list of track IDs inside that zone
    """
    enabled_polys: List[Tuple[Dict[str, Any], np.ndarray]] = []
    for zone in zones:
        if not zone.get("enabled", True):
            continue
        if len(zone.get("points", [])) < 3:
            continue
        enabled_polys.append((zone, zone_to_pixel_polygon(zone, frame_w, frame_h)))

    breach_ids: List[int] = []
    breached_zone_names: List[str] = []
    zone_breaches: Dict[str, List[int]] = {}

    if not enabled_polys:
        for person in tracked_people:
            person["in_danger_zone"] = False
            person["danger_zones"] = []
        return False, breach_ids, breached_zone_names, zone_breaches

    for person in tracked_people:
        x1, y1, x2, y2 = person["bbox"]
        w = x2 - x1
        h = y2 - y1
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0

        # Foot-line anchor points + body center anchor
        probe_points = [
            (float(cx), float(y2)),                  # bottom center (feet)
            (float(x1 + 0.25 * w), float(y2)),       # left foot region
            (float(x2 - 0.25 * w), float(y2)),       # right foot region
            (float(cx), float(y2 - 0.15 * h)),       # lower legs
            (float(cx), float(cy)),                  # torso center (overhead cams)
        ]

        person_zones: List[str] = []
        for zone, poly in enabled_polys:
            inside = any(
                cv2.pointPolygonTest(poly, pt, False) >= 0 for pt in probe_points
            )
            if inside:
                z_id = zone["id"]
                z_name = zone["name"]
                person_zones.append(z_name)
                zone_breaches.setdefault(z_id, []).append(person["track_id"])
                if z_name not in breached_zone_names:
                    breached_zone_names.append(z_name)

        person["in_danger_zone"] = len(person_zones) > 0
        person["danger_zones"] = person_zones

        if person["in_danger_zone"] and person["track_id"] not in breach_ids:
            breach_ids.append(person["track_id"])

    return len(breach_ids) > 0, breach_ids, breached_zone_names, zone_breaches
