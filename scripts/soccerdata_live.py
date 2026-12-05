"""Live event helpers for SoccerData's WhoScored source."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import soccerdata as sd

if __package__:
    from .pipeline_utils import shot_geometry
else:
    from pipeline_utils import shot_geometry

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
WHOSCORED_COMMAND_TIMEOUT_SECONDS = 20


class _DashboardWhoScored(sd.WhoScored):
    def _init_webdriver(self):
        driver = super()._init_webdriver()
        client_config = getattr(driver.command_executor, "client_config", None)
        if client_config is None:
            driver.quit()
            raise RuntimeError(
                "The WhoScored browser driver does not expose a command timeout."
            )
        client_config.timeout = WHOSCORED_COMMAND_TIMEOUT_SECONDS
        return driver


def make_whoscored_reader(season: int) -> sd.WhoScored:
    return _DashboardWhoScored(
        leagues="ENG-Premier League",
        seasons=season,
        headless=True,
    )


def season_start_year(on_date: date) -> int:
    return on_date.year if on_date.month >= 7 else on_date.year - 1


def fixtures_for_date(schedule: pd.DataFrame, on_date: date) -> pd.DataFrame:
    fixtures = (
        schedule.reset_index()
        if isinstance(schedule.index, pd.MultiIndex)
        else schedule.copy()
    )
    if "date" not in fixtures or "game_id" not in fixtures:
        raise ValueError("WhoScored schedule is missing fixture dates or game IDs.")
    fixture_dates = pd.to_datetime(fixtures["date"], utc=True, errors="coerce")
    return fixtures.loc[fixture_dates.dt.date == on_date].copy()


def available_fixture_dates(schedule: pd.DataFrame) -> list[date]:
    fixtures = (
        schedule.reset_index()
        if isinstance(schedule.index, pd.MultiIndex)
        else schedule.copy()
    )
    if "date" not in fixtures or "game_id" not in fixtures:
        raise ValueError("WhoScored schedule is missing fixture dates or game IDs.")
    fixture_dates = pd.to_datetime(fixtures["date"], utc=True, errors="coerce")
    return sorted(
        {
            fixture_date
            for fixture_date in fixture_dates.dt.date
            if pd.notna(fixture_date)
        }
    )


def _qualifier_names(value: Any) -> set[str]:
    if not isinstance(value, list):
        return set()
    names = set()
    for qualifier in value:
        if not isinstance(qualifier, dict):
            continue
        qualifier_type = qualifier.get("type") or {}
        name = qualifier_type.get("displayName")
        if name:
            names.add(str(name).casefold())
    return names


def _number(value: Any, *, scale: float = 1.0) -> float | None:
    if pd.isna(value):
        return None
    try:
        return float(value) * scale
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid WhoScored coordinate: {value!r}.") from error


def _event_text(value: Any) -> str:
    return "" if pd.isna(value) else str(value)


def _event_timestamp(event: pd.Series) -> str:
    minute = event.get("expanded_minute")
    if pd.isna(minute):
        minute = event.get("minute")
    minute_number = _number(minute)
    minute_text = (
        str(int(minute_number))
        if minute_number is not None and minute_number.is_integer()
        else _event_text(minute)
    )
    timestamp = f"{minute_text}'"
    second = _number(event.get("second"))
    if second is not None:
        timestamp = f"{timestamp} {int(second):02d}s"
    return timestamp


def _shot_outcome(event_type: str, is_goal: bool, qualifiers: set[str]) -> str:
    normalized_type = event_type.casefold()
    if is_goal or normalized_type == "goal":
        return "Goal"
    if "block" in normalized_type or "blocked" in qualifiers:
        return "Blocked"
    if "saved" in normalized_type:
        return "Saved"
    if "missed" in normalized_type or "post" in normalized_type:
        return "Off Target"
    return event_type or "Unknown"


def _body_part(qualifiers: set[str]) -> str | None:
    if "head" in qualifiers or "header" in qualifiers:
        return "Head"
    if "leftfoot" in qualifiers or "rightfoot" in qualifiers:
        return "Foot"
    if "otherbodypart" in qualifiers:
        return "Other"
    return None


def normalize_whoscored_shots(
    events: pd.DataFrame,
    *,
    match_id: str,
    match_name: str,
    home_team: str,
    away_team: str,
) -> pd.DataFrame:
    columns = [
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
    if events.empty:
        return pd.DataFrame(columns=columns)
    if "is_shot" not in events:
        raise ValueError("WhoScored event data is missing the is_shot field.")

    shot_events = events[events["is_shot"].fillna(False).astype(bool)]
    rows = []
    for _, event in shot_events.iterrows():
        x = _number(event.get("x"), scale=PITCH_LENGTH / 100)
        y = _number(event.get("y"), scale=PITCH_WIDTH / 100)
        if x is None or y is None:
            raise ValueError("WhoScored marked a shot without a location.")
        distance, angle = shot_geometry(
            x,
            y,
            goal_x=PITCH_LENGTH,
            goal_y=PITCH_WIDTH / 2,
            goal_width=8.0,
        )
        qualifiers = _qualifier_names(event.get("qualifiers"))
        event_type = _event_text(event.get("type"))
        is_goal = (
            pd.notna(event.get("is_goal")) and bool(event.get("is_goal"))
        ) or event_type.casefold() == "goal"
        blocked = "blocked" in qualifiers or "block" in event_type.casefold()
        endpoint_x = event.get("blocked_x") if blocked else event.get("end_x")
        endpoint_y = event.get("blocked_y") if blocked else event.get("end_y")
        period_minute = event.get("expanded_minute")
        if pd.isna(period_minute):
            period_minute = event.get("minute")
        minute = _event_text(period_minute)
        second = event.get("second")
        timestamp = f"{minute}'"
        if pd.notna(second):
            timestamp = f"{timestamp} {int(float(second)):02d}s"
        shot_type = (
            "Penalty"
            if "penalty" in qualifiers
            else "Free Kick"
            if any("freekick" in qualifier for qualifier in qualifiers)
            else None
        )
        rows.append(
            {
                "match_id": str(match_id),
                "match_name": match_name,
                "home_team": home_team,
                "away_team": away_team,
                "event_id": _event_text(event.get("event_id")),
                "player_id": _event_text(event.get("player_id")),
                "player_name": event.get("player"),
                "team": event.get("team"),
                "period": event.get("period"),
                "timestamp": timestamp,
                "x": x,
                "y": y,
                "shot_end_x": _number(endpoint_x, scale=PITCH_LENGTH / 100),
                "shot_end_y": _number(endpoint_y, scale=PITCH_WIDTH / 100),
                "shot_end_z": None,
                "goal_position_y": _number(
                    event.get("goal_mouth_y"), scale=PITCH_WIDTH / 100
                ),
                "distance_units": distance,
                "angle_radians": angle,
                "under_pressure": None,
                "first_time": (
                    1.0 if "firsttouch" in qualifiers else None
                ),
                "body_part": _body_part(qualifiers),
                "shot_type": shot_type,
                "play_pattern": None,
                "shot_outcome": _shot_outcome(event_type, is_goal, qualifiers),
                "statsbomb_xg": None,
                "goal": int(is_goal),
                "data_provider": "WhoScored via SoccerData",
            }
        )
    return pd.DataFrame(rows, columns=columns)


def normalize_whoscored_passes(events: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "event_id",
        "period",
        "timestamp",
        "team",
        "player",
        "outcome",
        "x",
        "y",
        "end_x",
        "end_y",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)
    if "type" not in events:
        raise ValueError("WhoScored event data is missing the type field.")

    event_types = events["type"].astype("string").str.casefold()
    passes = events[event_types.isin({"pass", "cross"})]
    rows = []
    for _, event in passes.iterrows():
        rows.append(
            {
                "event_id": _event_text(event.get("event_id")),
                "period": event.get("period"),
                "timestamp": _event_timestamp(event),
                "team": event.get("team"),
                "player": event.get("player"),
                "outcome": _event_text(event.get("outcome_type")),
                "x": _number(event.get("x"), scale=PITCH_LENGTH / 100),
                "y": _number(event.get("y"), scale=PITCH_WIDTH / 100),
                "end_x": _number(event.get("end_x"), scale=PITCH_LENGTH / 100),
                "end_y": _number(event.get("end_y"), scale=PITCH_WIDTH / 100),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def normalize_whoscored_touches(events: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "event_id",
        "period",
        "timestamp",
        "team",
        "player",
        "event_type",
        "x",
        "y",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)
    if "type" not in events:
        raise ValueError("WhoScored event data is missing the type field.")

    non_play_event_types = {
        "start",
        "end",
        "card",
        "substitutionon",
        "substitutionoff",
    }
    event_types = events["type"].astype("string").str.casefold()
    touch_events = events[
        ~event_types.str.replace(" ", "", regex=False).isin(non_play_event_types)
    ]
    rows = []
    for _, event in touch_events.iterrows():
        player = event.get("player")
        team = event.get("team")
        x = _number(event.get("x"), scale=PITCH_LENGTH / 100)
        y = _number(event.get("y"), scale=PITCH_WIDTH / 100)
        if pd.isna(player) or pd.isna(team) or x is None or y is None:
            continue
        rows.append(
            {
                "event_id": _event_text(event.get("event_id")),
                "period": event.get("period"),
                "timestamp": _event_timestamp(event),
                "team": team,
                "player": player,
                "event_type": _event_text(event.get("type")),
                "x": x,
                "y": y,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def normalize_whoscored_fouls(events: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "event_id",
        "period",
        "timestamp",
        "team",
        "player",
        "fouled_team",
        "fouled_player",
        "card_type",
        "x",
        "y",
    ]
    if events.empty:
        return pd.DataFrame(columns=columns)
    if "type" not in events:
        raise ValueError("WhoScored event data is missing the type field.")
    if "outcome_type" not in events:
        raise ValueError("WhoScored event data is missing the outcome_type field.")

    def pair_key(event: pd.Series) -> tuple[str, float, float] | None:
        minute = event.get("expanded_minute")
        if pd.isna(minute):
            minute = event.get("minute")
        second = event.get("second")
        period = event.get("period")
        if pd.isna(minute) or pd.isna(second) or pd.isna(period):
            return None
        minute_number = _number(minute)
        second_number = _number(second)
        if minute_number is None or second_number is None:
            return None
        return (_event_text(period), minute_number, second_number)

    event_types = events["type"].astype("string")
    fouls = events[event_types.str.contains("foul", case=False, na=False)]
    events_by_time: dict[tuple[str, float, float], dict[str, list[pd.Series]]] = {}
    foul_records = list(fouls.iterrows())
    for _, event in foul_records:
        outcome = _event_text(event.get("outcome_type")).casefold()
        if outcome not in {"successful", "unsuccessful"}:
            continue
        key = pair_key(event)
        if key is None:
            continue
        events_by_time.setdefault(
            key, {"successful": [], "unsuccessful": []}
        )[outcome].append(event)

    rows = []
    for _, event in foul_records:
        if _event_text(event.get("outcome_type")).casefold() != "unsuccessful":
            continue

        fouled_team = None
        fouled_player = None
        key = pair_key(event)
        if key is not None:
            matching_events = events_by_time.get(key, {})
            successful_events = matching_events.get("successful", [])
            unsuccessful_events = matching_events.get("unsuccessful", [])
            if (
                len(successful_events) == 1
                and len(unsuccessful_events) == 1
                and _event_text(successful_events[0].get("team"))
                != _event_text(event.get("team"))
            ):
                fouled_team = successful_events[0].get("team")
                fouled_player = successful_events[0].get("player")

        rows.append(
            {
                "event_id": _event_text(event.get("event_id")),
                "period": event.get("period"),
                "timestamp": _event_timestamp(event),
                "team": event.get("team"),
                "player": event.get("player"),
                "fouled_team": fouled_team,
                "fouled_player": fouled_player,
                "card_type": _event_text(event.get("card_type")),
                "x": _number(event.get("x"), scale=PITCH_LENGTH / 100),
                "y": _number(event.get("y"), scale=PITCH_WIDTH / 100),
            }
        )
    return pd.DataFrame(rows, columns=columns)
