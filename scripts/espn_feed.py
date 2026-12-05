"""Fetch and normalize ESPN soccer match events."""

from __future__ import annotations

import json
from datetime import date
from typing import Any
from urllib.request import Request, urlopen

import pandas as pd

if __package__:
    from .model_scoring import score_shots
    from .pipeline_utils import shot_geometry
else:
    from model_scoring import score_shots
    from pipeline_utils import shot_geometry

SCOREBOARD_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/scoreboard"
)
SUMMARY_URL = (
    "https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary"
)
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
SHOT_COLUMNS = [
    "match_id",
    "match_name",
    "home_team",
    "away_team",
    "event_id",
    "player_id",
    "player_name",
    "team",
    "period",
    "timestamp",
    "x",
    "y",
    "shot_end_x",
    "shot_end_y",
    "shot_end_z",
    "goal_position_y",
    "distance_units",
    "angle_radians",
    "under_pressure",
    "first_time",
    "body_part",
    "shot_type",
    "play_pattern",
    "shot_outcome",
    "statsbomb_xg",
    "goal",
    "data_provider",
]


def _fetch_json(url: str) -> dict[str, Any]:
    request = Request(url, headers={"User-Agent": "xSO-Model/1.0"})
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if not isinstance(payload, dict):
        raise TypeError("ESPN response must be a JSON object.")
    return payload


def fetch_scoreboard(on_date: date) -> dict[str, Any]:
    date_key = on_date.strftime("%Y%m%d")
    return _fetch_json(f"{SCOREBOARD_URL}?dates={date_key}")


def live_matches_from_scoreboard(scoreboard: dict[str, Any]) -> list[dict[str, Any]]:
    matches = []
    for event in scoreboard.get("events", []):
        competition = (event.get("competitions") or [{}])[0]
        status = competition.get("status", {}).get("type", {})
        if status.get("state") != "in":
            continue

        teams = {
            competitor.get("homeAway"): competitor
            for competitor in competition.get("competitors", [])
        }
        home = teams.get("home", {})
        away = teams.get("away", {})
        home_name = (home.get("team") or {}).get("displayName")
        away_name = (away.get("team") or {}).get("displayName")
        event_id = event.get("id")
        if not event_id or not home_name or not away_name:
            continue

        matches.append(
            {
                "event_id": str(event_id),
                "name": str(event.get("name") or f"{away_name} at {home_name}"),
                "home_team": str(home_name),
                "away_team": str(away_name),
                "home_score": str(home.get("score", "0")),
                "away_score": str(away.get("score", "0")),
                "status": str(status.get("detail") or status.get("description") or "Live"),
                "clock": str(competition.get("status", {}).get("displayClock") or ""),
            }
        )
    return matches


def fetch_match_summary(event_id: str) -> dict[str, Any]:
    return _fetch_json(f"{SUMMARY_URL}?event={event_id}")


def _scaled_coordinate(value: Any, scale: float, field_name: str) -> float:
    try:
        coordinate = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"ESPN shot event is missing {field_name}.") from error
    if not 0 <= coordinate <= 100:
        raise ValueError(
            f"ESPN {field_name} coordinate {coordinate} is outside 0-100."
        )
    return coordinate * scale / 100


def parse_match_summary(
    summary: dict[str, Any],
    *,
    match_id: str = "espn_live",
    match_name: str = "",
    expected_teams: tuple[str, str] | None = None,
    validate_totals: bool = True,
) -> pd.DataFrame:
    expected_shots: dict[str, int] = {}
    team_sides: dict[str, str] = {}
    for team_record in summary.get("boxscore", {}).get("teams", []):
        team_name = team_record.get("team", {}).get("displayName")
        total_shots = next(
            (
                statistic.get("displayValue")
                for statistic in team_record.get("statistics", [])
                if statistic.get("name") == "totalShots"
            ),
            None,
        )
        if team_name:
            team_sides[str(team_name)] = str(team_record.get("homeAway", ""))
            if total_shots is not None:
                expected_shots[str(team_name)] = int(total_shots)

    if len(team_sides) != 2:
        raise ValueError("ESPN response did not identify exactly two match teams.")
    home_team = next((team for team, side in team_sides.items() if side == "home"), None)
    away_team = next((team for team, side in team_sides.items() if side == "away"), None)
    if not home_team or not away_team:
        raise ValueError("ESPN response did not identify home and away teams.")
    if expected_teams is not None and set(team_sides) != set(expected_teams):
        raise ValueError("ESPN response did not contain the expected match teams.")

    rows = []
    for item in summary.get("commentary", []):
        play = item.get("play") or {}
        play_type = play.get("type") or {}
        event_type = str(play_type.get("type", "")).casefold()
        if not (
            event_type.startswith("shot-")
            or event_type == "goal"
            or event_type.startswith("penalty-")
        ):
            continue

        team = (play.get("team") or {}).get("displayName")
        if team not in team_sides:
            raise ValueError(f"Unexpected team on ESPN shot event: {team!r}.")
        participants = play.get("participants") or []
        athlete = (
            (participants[0].get("athlete") or {})
            if participants and isinstance(participants[0], dict)
            else {}
        )
        event_text = str(play.get("text") or "")
        normalized_text = event_text.casefold()
        x = _scaled_coordinate(play.get("fieldPositionX"), PITCH_LENGTH, "x")
        y = _scaled_coordinate(play.get("fieldPositionY"), PITCH_WIDTH, "y")
        end_x = _scaled_coordinate(play.get("fieldPosition2X"), PITCH_LENGTH, "end x")
        end_y = _scaled_coordinate(
            play.get("fieldPosition2Y"), PITCH_WIDTH, "end y"
        )
        raw_goal_position_y = play.get("goalPositionY")
        if raw_goal_position_y is None:
            raw_goal_position_y = play.get("fieldPosition2Y")
        goal_position_y = _scaled_coordinate(
            raw_goal_position_y, PITCH_WIDTH, "goal position y"
        )
        distance, angle = shot_geometry(
            x,
            y,
            goal_x=PITCH_LENGTH,
            goal_y=PITCH_WIDTH / 2,
            goal_width=8.0,
        )
        is_goal = event_type == "goal" or event_type.endswith("-scored")
        body_part = (
            "Head"
            if "header" in normalized_text
            else "Foot"
            if "footed" in normalized_text
            else None
        )
        shot_type = (
            "Penalty"
            if event_type.startswith("penalty-")
            else "Free Kick"
            if "free kick" in normalized_text
            else None
        )
        rows.append(
            {
                "match_id": str(match_id),
                "match_name": match_name,
                "home_team": home_team,
                "away_team": away_team,
                "event_id": str(play.get("id", "")),
                "player_id": str(athlete.get("id") or athlete.get("displayName", "")),
                "player_name": athlete.get("displayName"),
                "team": team,
                "period": (play.get("period") or {}).get("number"),
                "timestamp": (item.get("time") or {}).get("displayValue"),
                "x": x,
                "y": y,
                "shot_end_x": end_x,
                "shot_end_y": end_y,
                "shot_end_z": None,
                "goal_position_y": goal_position_y,
                "distance_units": distance,
                "angle_radians": angle,
                "under_pressure": None,
                "first_time": None,
                "body_part": body_part,
                "shot_type": shot_type,
                "play_pattern": None,
                "shot_outcome": play_type.get("text", event_type),
                "statsbomb_xg": None,
                "goal": int(is_goal),
                "data_provider": "ESPN",
            }
        )

    if not rows:
        if validate_totals:
            raise ValueError("ESPN response contained no shot events.")
        return pd.DataFrame(columns=SHOT_COLUMNS)

    shots = pd.DataFrame(rows, columns=SHOT_COLUMNS)
    if validate_totals:
        if set(expected_shots) != set(team_sides):
            raise ValueError("ESPN response did not provide shot totals for both teams.")
        actual_shots = shots["team"].value_counts().to_dict()
        if any(
            actual_shots.get(team, 0) != total
            for team, total in expected_shots.items()
        ):
            raise ValueError(
                "ESPN shot events do not match the box-score shot totals: "
                f"events={actual_shots}, totals={expected_shots}."
            )
    return shots
