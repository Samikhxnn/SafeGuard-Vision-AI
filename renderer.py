"""High-contrast modern OpenCV frame renderer for safety analytics."""

import math
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np

from danger_zone import zone_to_pixel_polygon


# BGR palette
COLOR_SAFE = (129, 185, 16)         # Emerald #10b981
COLOR_HELMET = (212, 182, 6)        # Cyan #06b6d4
COLOR_NO_HELMET = (22, 115, 249)    # Vibrant Orange #f97316
COLOR_DANGER = (68, 68, 239)        # Crimson #ef4444
COLOR_CRITICAL = (48, 23, 255)      # Intense Red #ff1730
COLOR_DARK_BG = (24, 18, 13)        # Deep slate
COLOR_WHITE = (245, 247, 250)


def _hex_to_bgr(hex_color: str, fallback: Tuple[int, int, int] = COLOR_DANGER) -> Tuple[int, int, int]:
    try:
        h = hex_color.lstrip("#")
        if len(h) != 6:
            return fallback
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        return (b, g, r)
    except Exception:
        return fallback


def _draw_label_pill(
    frame: np.ndarray,
    text: str,
    org: Tuple[int, int],
    bg_color: Tuple[int, int, int],
    text_color: Tuple[int, int, int] = COLOR_WHITE,
    font_scale: float = 0.52,
    thickness: int = 1,
    alpha: float = 0.85,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 7, 5
    x, y = org
    h_img, w_img = frame.shape[:2]

    x1 = max(0, min(x, w_img - tw - 2 * pad_x))
    y1 = max(0, min(y - th - 2 * pad_y, h_img - th - 2 * pad_y))
    x2 = min(w_img, x1 + tw + 2 * pad_x)
    y2 = min(h_img, y1 + th + 2 * pad_y)

    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_color, dtype=np.uint8)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.putText(
        frame,
        text,
        (x1 + pad_x, y2 - pad_y - baseline // 2 + 1),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_corner_box(
    frame: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: Tuple[int, int, int],
    thickness: int = 2,
    accent: bool = False,
) -> None:
    # Subtle full frame outline
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 1 if not accent else 2, cv2.LINE_AA)

    # Bold tactical corner brackets
    corner_len = max(10, min(26, int(min(x2 - x1, y2 - y1) * 0.22)))
    t = thickness + 1

    # Top-left
    cv2.line(frame, (x1, y1), (x1 + corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y1), (x1, y1 + corner_len), color, t, cv2.LINE_AA)
    # Top-right
    cv2.line(frame, (x2, y1), (x2 - corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y1), (x2, y1 + corner_len), color, t, cv2.LINE_AA)
    # Bottom-left
    cv2.line(frame, (x1, y2), (x1 + corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x1, y2), (x1, y2 - corner_len), color, t, cv2.LINE_AA)
    # Bottom-right
    cv2.line(frame, (x2, y2), (x2 - corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(frame, (x2, y2), (x2, y2 - corner_len), color, t, cv2.LINE_AA)


def render_frame(
    frame: np.ndarray,
    tracked_people: List[Dict[str, Any]],
    helmets: List[Dict[str, Any]],
    zones: List[Dict[str, Any]],
    zone_breaches: Dict[str, List[int]],
    live_fps: float = 0.0,
    show_hud: bool = True,
    show_helmets: bool = True,
) -> np.ndarray:
    """Render danger zones, helmets, tracked humans, and live HUD onto a frame copy."""
    out = frame.copy()
    h_img, w_img = out.shape[:2]
    pulse = 0.5 + 0.5 * math.sin(time.time() * 7.0)

    # 1. Render Danger Zones first (underneath bounding boxes)
    active_zones = [z for z in zones if z.get("enabled", True) and len(z.get("points", [])) >= 3]
    if active_zones:
        zone_overlay = out.copy()
        for zone in active_zones:
            z_id = zone["id"]
            breach_ids = zone_breaches.get(z_id, [])
            is_breached = len(breach_ids) > 0
            poly = zone_to_pixel_polygon(zone, w_img, h_img)

            base_bgr = _hex_to_bgr(zone.get("color", "#ef4444"))
            fill_bgr = COLOR_CRITICAL if is_breached else base_bgr
            cv2.fillPoly(zone_overlay, [poly], fill_bgr)

        fill_alpha = 0.30 + (0.14 * pulse if zone_breaches else 0.0)
        cv2.addWeighted(zone_overlay, fill_alpha, out, 1.0 - fill_alpha, 0, out)

        for zone in active_zones:
            z_id = zone["id"]
            breach_ids = zone_breaches.get(z_id, [])
            is_breached = len(breach_ids) > 0
            poly = zone_to_pixel_polygon(zone, w_img, h_img)
            base_bgr = _hex_to_bgr(zone.get("color", "#ef4444"))
            border_bgr = COLOR_CRITICAL if is_breached else base_bgr
            border_thickness = 3 if is_breached else 2

            cv2.polylines(out, [poly], isClosed=True, color=border_bgr, thickness=border_thickness, lineType=cv2.LINE_AA)

            # Vertex nodes
            for pt in poly:
                cv2.circle(out, (int(pt[0]), int(pt[1])), 4, COLOR_WHITE, -1, cv2.LINE_AA)
                cv2.circle(out, (int(pt[0]), int(pt[1])), 4, border_bgr, 1, cv2.LINE_AA)

            # Zone header label near top-most vertex
            top_idx = int(np.argmin(poly[:, 1]))
            lx, ly = int(poly[top_idx][0]), max(26, int(poly[top_idx][1]) - 6)
            label_text = (
                f"BREACH: {zone['name'].upper()} ({len(breach_ids)})"
                if is_breached
                else f"DANGER ZONE: {zone['name'].upper()}"
            )
            _draw_label_pill(
                out,
                label_text,
                (lx, ly),
                bg_color=COLOR_CRITICAL if is_breached else (40, 35, 165),
                font_scale=0.5,
                thickness=1,
                alpha=0.9,
            )

    # 2. Render detected helmets
    if show_helmets:
        for hel in helmets:
            x1, y1, x2, y2 = hel["bbox"]
            cv2.rectangle(out, (x1, y1), (x2, y2), COLOR_HELMET, 2, cv2.LINE_AA)
            _draw_label_pill(
                out,
                f"HELMET {hel['conf']:.2f}",
                (x1, max(20, y1 - 4)),
                bg_color=(140, 115, 10),
                font_scale=0.42,
                thickness=1,
                alpha=0.8,
            )

    # 3. Render tracked humans with priority status colors
    for person in tracked_people:
        x1, y1, x2, y2 = person["bbox"]
        track_id = person["track_id"]
        id_str = f"ID:{track_id}" if track_id >= 0 else "PERSON"
        helmet_status = person.get(
            "helmet_status",
            "helmet" if person.get("has_helmet", True) else "no_helmet",
        )
        in_danger = person.get("in_danger_zone", False)
        hel_hits = int(person.get("helmet_frames", 0))
        obs_frames = int(person.get("observed_frames", 0))
        win_size = int(person.get("window_size", 8))

        if helmet_status == "no_helmet" and in_danger:
            color = COLOR_CRITICAL
            status_text = f"{id_str} | NO HELMET ({hel_hits}/{win_size}) + DANGER!"
            accent = True
        elif in_danger:
            color = COLOR_DANGER
            status_text = f"{id_str} | DANGER ZONE!"
            accent = True
        elif helmet_status == "no_helmet":
            color = COLOR_NO_HELMET
            status_text = f"{id_str} | NO HELMET ({hel_hits}/{win_size})"
            accent = True
        elif helmet_status == "checking":
            color = COLOR_HELMET
            status_text = f"{id_str} | CHECKING {obs_frames}/{win_size}"
            accent = False
        else:
            color = COLOR_SAFE
            status_text = f"{id_str} | HELMET ({hel_hits}/{win_size})"
            accent = False

        _draw_corner_box(out, x1, y1, x2, y2, color, thickness=2, accent=accent)

        # Foot-anchor marker when danger zones exist
        if active_zones:
            fx, fy = person["foot_point"]
            cv2.circle(out, (fx, fy), 5, color, -1, cv2.LINE_AA)
            cv2.circle(out, (fx, fy), 7, COLOR_WHITE, 1, cv2.LINE_AA)

        # Primary badge above box
        badge_y = y1 - 4 if y1 > 28 else min(h_img - 6, y2 + 24)
        _draw_label_pill(
            out,
            status_text,
            (x1, badge_y),
            bg_color=color,
            font_scale=0.5,
            thickness=1 if not accent else 2,
            alpha=0.9,
        )

    # 4. Subtle on-frame HUD (FPS & active alert banner)
    if show_hud:
        _draw_label_pill(
            out,
            f"LIVE  {live_fps:4.1f} FPS  |  PEOPLE: {len(tracked_people)}",
            (14, 34),
            bg_color=COLOR_DARK_BG,
            font_scale=0.52,
            thickness=1,
            alpha=0.78,
        )

        no_helmet_cnt = sum(
            1
            for p in tracked_people
            if p.get("helmet_status") == "no_helmet"
        )
        breach_cnt = sum(1 for p in tracked_people if p.get("in_danger_zone", False))

        alert_parts = []
        if no_helmet_cnt > 0:
            alert_parts.append(f"NO HELMET ({no_helmet_cnt})")
        if breach_cnt > 0:
            alert_parts.append(f"DANGER ZONE BREACH ({breach_cnt})")

        if alert_parts:
            banner = "ALERT: " + "  +  ".join(alert_parts)
            border_c = COLOR_CRITICAL if breach_cnt > 0 else COLOR_NO_HELMET
            # Pulsing red border around entire frame on active alert
            if pulse > 0.35:
                cv2.rectangle(out, (2, 2), (w_img - 3, h_img - 3), border_c, 4)
            _draw_label_pill(
                out,
                banner,
                (14, 68),
                bg_color=border_c,
                font_scale=0.58,
                thickness=2,
                alpha=0.92,
            )

    return out
