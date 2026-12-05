"""Shared paths, geometry, and input validation for the xSO pipeline."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
INTERMEDIATE = ROOT / "data" / "intermediate"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "outputs" / "reports"
PLAYER_RANKINGS = ROOT / "outputs" / "player_rankings"
SHOT_MAPS = ROOT / "outputs" / "shot_maps"
SETTINGS_PATH = ROOT / "config" / "settings.json"

STATSBOMB_NUMERIC_FEATURES = [
    "distance_units",
    "angle_radians",
    "x",
    "y",
    "under_pressure",
    "first_time",
]
STATSBOMB_CATEGORICAL_FEATURES = ["body_part", "shot_type", "play_pattern"]
METRICA_FEATURES = [
    "distance_to_goal",
    "shot_angle",
    "lateral_offset",
    "nearest_defender_distance",
    "defenders_within_2m",
    "defenders_within_5m",
    "defenders_in_lane",
    "open_goal_width",
    "blocked_goal_width",
    "left_lane_open",
    "centre_lane_open",
    "right_lane_open",
    "goalkeeper_proxy_distance",
    "player_speed",
    "header",
]


def ensure_directories() -> None:
    for path in (INTERMEDIATE, PROCESSED, MODELS, REPORTS, PLAYER_RANKINGS, SHOT_MAPS):
        path.mkdir(parents=True, exist_ok=True)


def load_settings() -> dict[str, Any]:
    with SETTINGS_PATH.open(encoding="utf-8") as settings_file:
        return json.load(settings_file)


def point_to_segment_distance(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> float:
    dx, dy = bx - ax, by - ay
    denominator = dx * dx + dy * dy
    if denominator == 0:
        return math.hypot(px - ax, py - ay)
    projection = max(
        0.0,
        min(1.0, ((px - ax) * dx + (py - ay) * dy) / denominator),
    )
    return math.hypot(px - (ax + projection * dx), py - (ay + projection * dy))


def shot_geometry(
    x: float,
    y: float,
    *,
    goal_x: float,
    goal_y: float,
    goal_width: float,
) -> tuple[float, float]:
    """Return distance and subtended goal angle in the supplied coordinate units."""
    dx = goal_x - x
    dy = y - goal_y
    distance = math.hypot(dx, dy)
    half_width = goal_width / 2.0
    angle = abs(
        math.atan2(
            goal_width * dx,
            dx * dx + dy * dy - half_width * half_width,
        )
    )
    return distance, angle


def finite_number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def selected_row_from_plot_events(
    points: Sequence[dict[str, Any]],
    trace_rows: dict[int, list[int]],
    row_coordinates: dict[int, tuple[float, float]],
) -> int | None:
    candidates: list[tuple[float | None, int]] = []
    for point in points:
        curve_number = point.get("curveNumber", point.get("curve_number"))
        point_number = point.get("pointNumber", point.get("pointIndex"))
        row = None
        if curve_number is not None and point_number is not None:
            rows = trace_rows.get(int(curve_number))
            point_number = int(point_number)
            if rows is not None and 0 <= point_number < len(rows):
                row = rows[point_number]

        event_x = finite_number(point.get("x"))
        event_y = finite_number(point.get("y"))
        if event_x is not None and event_y is not None and row_coordinates:
            nearest_row = min(
                row_coordinates,
                key=lambda index: math.hypot(
                    event_x - row_coordinates[index][0],
                    event_y - row_coordinates[index][1],
                ),
            )
            nearest_distance = math.hypot(
                event_x - row_coordinates[nearest_row][0],
                event_y - row_coordinates[nearest_row][1],
            )
            row_coordinates_for_event = row_coordinates.get(row)
            mapped_distance = (
                math.hypot(
                    event_x - row_coordinates_for_event[0],
                    event_y - row_coordinates_for_event[1],
                )
                if row_coordinates_for_event
                else None
            )
            if mapped_distance is None or mapped_distance > nearest_distance:
                row = nearest_row
            candidates.append((nearest_distance, row))
        elif row is not None:
            candidates.append((None, row))

    if not candidates:
        return None
    coordinate_candidates = [
        (distance, index, row)
        for index, (distance, row) in enumerate(candidates)
        if distance is not None
    ]
    if coordinate_candidates:
        nearest_distance = min(item[0] for item in coordinate_candidates)
        return next(
            row
            for distance, _, row in coordinate_candidates
            if math.isclose(distance, nearest_distance, rel_tol=1e-9, abs_tol=1e-9)
        )
    return candidates[-1][1]


def mirror_team_shot_x(
    x_coordinates: Sequence[float],
    teams: Sequence[str],
    *,
    left_team: str,
    pitch_length: float,
) -> list[float]:
    if len(x_coordinates) != len(teams):
        raise ValueError("Shot coordinates and team labels must have equal lengths.")
    return [
        pitch_length - float(x) if team == left_team else float(x)
        for x, team in zip(x_coordinates, teams)
    ]


def shot_outcome_class(outcome: Any) -> str:
    text = str(outcome).upper()
    if "GOAL" in text:
        return "goal"
    if "BLOCK" in text:
        return "blocked"
    if "SAVED" in text or "ON TARGET" in text:
        return "on_target"
    if any(label in text for label in ("OFF T", "WAYWARD", "WOODWORK", "POST")):
        return "off_target"
    return "other"
