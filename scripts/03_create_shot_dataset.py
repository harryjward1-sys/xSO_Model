"""Create separate event-based StatsBomb and tracking-ready Metrica shot tables."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from pipeline_utils import (
    INTERMEDIATE,
    PROCESSED,
    ensure_directories,
    finite_number,
    shot_geometry,
)


def _named_value(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("name")
    return None


def create_statsbomb_shots() -> pd.DataFrame:
    events_path = INTERMEDIATE / "statsbomb_events.jsonl"
    if not events_path.exists():
        raise FileNotFoundError("Run 02_extract_events.py before creating shot data.")
    rows = []
    with events_path.open(encoding="utf-8") as events_file:
        for line in events_file:
            event = json.loads(line)
            shot = event.get("shot")
            if not isinstance(shot, dict):
                continue
            shot_type = _named_value(shot.get("type"))
            if int(event.get("period", 0)) > 4:
                continue
            location = event.get("location")
            if not isinstance(location, list) or len(location) < 2:
                continue
            x, y = finite_number(location[0]), finite_number(location[1])
            if x is None or y is None:
                continue
            end_location = shot.get("end_location")
            end_x = (
                finite_number(end_location[0])
                if isinstance(end_location, list) and len(end_location) >= 2
                else None
            )
            end_y = (
                finite_number(end_location[1])
                if isinstance(end_location, list) and len(end_location) >= 2
                else None
            )
            end_z = (
                finite_number(end_location[2])
                if isinstance(end_location, list) and len(end_location) >= 3
                else None
            )
            distance, angle = shot_geometry(
                x, y, goal_x=120.0, goal_y=40.0, goal_width=8.0
            )
            outcome = _named_value(shot.get("outcome"))
            rows.append(
                {
                    "match_id": str(event.get("match_id")),
                    "event_id": event.get("id"),
                    "competition_id": event.get("competition_id"),
                    "competition_name": event.get("competition_name"),
                    "season_id": event.get("season_id"),
                    "season_name": event.get("season_name"),
                    "match_date": event.get("match_date"),
                    "player_id": str(
                        (event.get("player") or {}).get("id", "")
                    ),
                    "player_name": (event.get("player") or {}).get("name"),
                    "team": (event.get("team") or {}).get("name"),
                    "period": event.get("period"),
                    "timestamp": event.get("timestamp"),
                    "x": x,
                    "y": y,
                    "shot_end_x": end_x,
                    "shot_end_y": end_y,
                    "shot_end_z": end_z,
                    "distance_units": distance,
                    "angle_radians": angle,
                    "under_pressure": (
                        float(bool(event["under_pressure"]))
                        if event.get("under_pressure") is not None
                        else None
                    ),
                    "first_time": (
                        float(bool(shot["first_time"]))
                        if shot.get("first_time") is not None
                        else None
                    ),
                    "body_part": _named_value(shot.get("body_part")),
                    "shot_type": shot_type,
                    "play_pattern": _named_value(event.get("play_pattern")),
                    "shot_outcome": outcome,
                    "statsbomb_xg": finite_number(shot.get("statsbomb_xg")),
                    "goal": int(outcome == "Goal"),
                }
            )
    if not rows:
        raise ValueError("No eligible StatsBomb shots were found.")
    shots = pd.DataFrame(rows)
    shots.to_csv(PROCESSED / "statsbomb_shots.csv", index=False)
    return shots


def create_metrica_shot_candidates() -> pd.DataFrame:
    events_path = INTERMEDIATE / "metrica_events.csv"
    if not events_path.exists():
        raise FileNotFoundError("Run 02_extract_events.py before creating shot data.")
    events = pd.read_csv(events_path, low_memory=False)
    shots = events[events["Type"].astype(str).str.upper().eq("SHOT")].copy()
    subtype = shots["Subtype"].fillna("").astype(str).str.upper()
    shots = shots[~subtype.str.contains("PENALTY")]
    if shots.empty:
        raise ValueError("No eligible Metrica shots were found.")
    shots.to_csv(INTERMEDIATE / "metrica_shot_candidates.csv", index=False)
    return shots


def main() -> None:
    ensure_directories()
    try:
        statsbomb = create_statsbomb_shots()
        metrica = create_metrica_shot_candidates()
    except (OSError, ValueError, json.JSONDecodeError, KeyError) as error:
        print(f"Shot dataset creation failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"Created {len(statsbomb):,} StatsBomb shot rows and "
        f"{len(metrica):,} Metrica shot candidates."
    )


if __name__ == "__main__":
    main()
