"""Readers and tracking-derived features for Metrica sample match formats."""

from __future__ import annotations

import math
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pipeline_utils import finite_number, point_to_segment_distance, shot_geometry

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_Y = PITCH_WIDTH / 2.0
GOAL_WIDTH = 7.32
TRACKING_TOLERANCE_SECONDS = 0.12


def read_events(
    path: Path,
    match_id: str,
    metadata_path: Path | None = None,
) -> pd.DataFrame:
    if path.suffix.lower() == ".json":
        if metadata_path is None:
            raise ValueError("Metrica EPTS events require their metadata XML file.")
        return _read_epts_events(path, match_id, metadata_path)

    events = pd.read_csv(path, low_memory=False)
    events["match_id"] = match_id
    events["event_id"] = events.index.astype(str)
    for column in ("Period", "Start Frame", "End Frame"):
        if column in events:
            events[column] = pd.to_numeric(events[column], errors="coerce")
    for column in ("Start Time [s]", "End Time [s]", "Start X", "Start Y", "End X", "End Y"):
        if column in events:
            events[column] = pd.to_numeric(events[column], errors="coerce")
    return events


def _read_epts_metadata(path: Path) -> dict[str, Any]:
    root = ET.parse(path).getroot()
    metadata = root.find("Metadata")
    if metadata is None:
        raise ValueError(f"No Metadata element found in {path}")

    global_config = metadata.find("GlobalConfig")
    if global_config is None:
        raise ValueError(f"No GlobalConfig element found in {path}")

    parameters = {
        parameter.findtext("Name"): parameter.findtext("Value")
        for parameter in global_config.findall(
            "./ProviderGlobalParameters/ProviderParameter"
        )
        if parameter.findtext("Value")
    }
    frame_rate = int(global_config.findtext("FrameRate", "0"))
    if frame_rate <= 0:
        raise ValueError(f"Invalid frame rate in {path}")

    team_elements = metadata.findall("./Teams/Team")
    score = metadata.find("./Sessions/Session/MatchParameters/Score")
    if score is not None:
        home_id = score.get("idLocalTeam")
        away_id = score.get("idVisitingTeam")
    elif len(team_elements) >= 2:
        home_id, away_id = team_elements[0].get("id"), team_elements[1].get("id")
    else:
        raise ValueError(f"Could not determine teams in {path}")

    teams = {
        team.get("id"): {
            "name": team.findtext("Name", team.get("id", "")),
            "side": "Home" if team.get("id") == home_id else "Away",
            "attack_direction": next(
                (
                    parameter.findtext("Value")
                    for parameter in team.findall(
                        "./ProviderTeamsParameters/ProviderParameter"
                    )
                    if parameter.findtext("Name") == "attack_direction_first_half"
                ),
                None,
            ),
        }
        for team in team_elements
    }
    players = {
        player.get("id"): {
            "name": player.findtext("Name", player.get("id", "")),
            "team_id": player.get("teamId"),
        }
        for player in metadata.findall("./Players/Player")
    }
    player_channels = {
        channel.get("id"): (channel.get("playerId"), channel.get("channelId"))
        for channel in metadata.findall("./PlayerChannels/PlayerChannel")
    }
    periods = []
    for period_number, period_name in enumerate(
        ("first_half", "second_half", "first_extra_half", "second_extra_half"),
        start=1,
    ):
        start = parameters.get(f"{period_name}_start")
        end = parameters.get(f"{period_name}_end")
        if not start or not end:
            break
        periods.append((period_number, int(start), int(end)))

    data_formats = root.findall("./DataFormatSpecifications/DataFormatSpecification")
    if not periods or not data_formats:
        raise ValueError(f"Missing period or tracking format metadata in {path}")

    return {
        "frame_rate": frame_rate,
        "teams": teams,
        "players": players,
        "player_channels": player_channels,
        "periods": periods,
        "data_formats": data_formats,
    }


def _epts_period_start(
    metadata: dict[str, Any],
    period_number: int,
) -> int:
    for current_period, start, _ in metadata["periods"]:
        if current_period == period_number:
            return start
    raise ValueError(f"No period {period_number} in Metrica metadata")


def _read_epts_events(path: Path, match_id: str, metadata_path: Path) -> pd.DataFrame:
    metadata = _read_epts_metadata(metadata_path)
    with path.open(encoding="utf-8") as events_file:
        payload = json.load(events_file)
    raw_events = payload.get("data")
    if not isinstance(raw_events, list):
        raise ValueError(f"Unexpected Metrica EPTS events format: {path}")

    rows = []
    for raw_event in raw_events:
        period = int(raw_event["period"])
        start = raw_event.get("start") or {}
        end = raw_event.get("end") or {}
        period_start = _epts_period_start(metadata, period)
        frame_rate = metadata["frame_rate"]
        event_type = raw_event.get("type") or {}
        subtypes = raw_event.get("subtypes")
        if isinstance(subtypes, list):
            subtype = "|".join(
                str(item.get("name", "")) for item in subtypes if isinstance(item, dict)
            )
        elif isinstance(subtypes, dict):
            subtype = str(subtypes.get("name", ""))
        else:
            subtype = ""

        team_data = metadata["teams"].get((raw_event.get("team") or {}).get("id"))
        if team_data is None:
            raise ValueError(
                f"Unknown Metrica team in event {raw_event.get('index')}"
            )
        team_id = (raw_event.get("team") or {}).get("id")
        attack_right = team_data["attack_direction"] == "left_to_right"
        if period % 2 == 0:
            attack_right = not attack_right

        def event_time(event_part: dict[str, Any]) -> float | None:
            frame = finite_number(event_part.get("frame"))
            if frame is not None:
                return (frame - period_start) / frame_rate
            timestamp = finite_number(event_part.get("time"))
            if timestamp is not None:
                return timestamp - period_start / frame_rate
            return None

        from_player = raw_event.get("from") or {}
        to_player = raw_event.get("to") or {}
        rows.append(
            {
                "match_id": match_id,
                "event_id": str(raw_event.get("index", len(rows))),
                "Type": str(event_type.get("name", "")).upper(),
                "Subtype": subtype,
                "Period": period,
                "Start Frame": start.get("frame"),
                "End Frame": end.get("frame"),
                "Start Time [s]": event_time(start),
                "End Time [s]": event_time(end),
                "Start X": finite_number(start.get("x")),
                "Start Y": finite_number(start.get("y")),
                "End X": finite_number(end.get("x")),
                "End Y": finite_number(end.get("y")),
                "From": from_player.get("name"),
                "To": to_player.get("name"),
                "Team": team_data["name"],
                "attack_right": attack_right,
                "team_id": team_id,
            }
        )
    return pd.DataFrame(rows)


def _read_team_tracking(path: Path, side: str) -> tuple[pd.DataFrame, list[str]]:
    header = pd.read_csv(path, header=None, nrows=3, dtype=str)
    data = pd.read_csv(path, header=2, low_memory=False)
    if data.shape[1] < 5:
        raise ValueError(f"Unexpected Metrica tracking format: {path}")

    result = pd.DataFrame(
        {
            "period": pd.to_numeric(data.iloc[:, 0], errors="coerce"),
            "frame": pd.to_numeric(data.iloc[:, 1], errors="coerce"),
            "time": pd.to_numeric(data.iloc[:, 2], errors="coerce"),
        }
    )
    player_ids: list[str] = []
    for x_index in range(3, data.shape[1] - 1, 2):
        label = header.iat[2, x_index]
        if not isinstance(label, str) or not re.fullmatch(r"Player\d+", label):
            continue
        player_id = label.strip()
        player_ids.append(player_id)
        result[f"{side}_{player_id}_x"] = pd.to_numeric(
            data.iloc[:, x_index], errors="coerce"
        )
        result[f"{side}_{player_id}_y"] = pd.to_numeric(
            data.iloc[:, x_index + 1], errors="coerce"
        )
    if not player_ids:
        raise ValueError(f"No player coordinates found in {path}")
    result = result.dropna(subset=["period", "time"]).sort_values(
        ["period", "time"], kind="stable"
    )
    return result.reset_index(drop=True), player_ids


def load_tracking_game(
    game_dir: Path,
    game_id: str,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    metadata_path = game_dir / f"{game_id}_metadata.xml"
    if metadata_path.exists():
        return _load_epts_tracking(game_dir, game_id, metadata_path)

    home_path = game_dir / f"{game_id}_RawTrackingData_Home_Team.csv"
    away_path = game_dir / f"{game_id}_RawTrackingData_Away_Team.csv"
    home, home_players = _read_team_tracking(home_path, "Home")
    away, away_players = _read_team_tracking(away_path, "Away")
    tracking = home.merge(
        away,
        on=["period", "frame", "time"],
        how="inner",
        validate="one_to_one",
    )
    return tracking, {"Home": home_players, "Away": away_players}


def _load_epts_tracking(
    game_dir: Path,
    game_id: str,
    metadata_path: Path,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    metadata = _read_epts_metadata(metadata_path)
    tracking_path = game_dir / f"{game_id}_tracking.txt"
    players: dict[str, list[str]] = {"Home": [], "Away": []}
    rows: list[dict[str, Any]] = []

    with tracking_path.open(encoding="ascii") as tracking_file:
        for line_number, raw_line in enumerate(tracking_file, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                frame = int(line.split(":", 1)[0])
            except ValueError as error:
                raise ValueError(
                    f"Invalid frame number on line {line_number} of {tracking_path}"
                ) from error

            data_format = next(
                (
                    item
                    for item in metadata["data_formats"]
                    if int(item.get("startFrame")) <= frame <= int(item.get("endFrame"))
                ),
                None,
            )
            if data_format is None:
                continue
            separator = data_format.get("separator", ":")
            parts = line.split(separator, maxsplit=2)
            if len(parts) < 2:
                raise ValueError(
                    f"Malformed tracking row on line {line_number} of {tracking_path}"
                )
            player_values = parts[1].split(";")
            player_register = data_format.find("./SplitRegister")
            player_groups = (
                player_register.findall("./SplitRegister")
                if player_register is not None
                else []
            )
            if len(player_values) != len(player_groups):
                raise ValueError(
                    f"Tracking row {line_number} has {len(player_values)} player "
                    f"entries; metadata specifies {len(player_groups)}"
                )

            period_data = next(
                (
                    (period, start, end)
                    for period, start, end in metadata["periods"]
                    if start <= frame <= end
                ),
                None,
            )
            if period_data is None:
                continue
            period, period_start, _ = period_data
            row: dict[str, Any] = {
                "period": period,
                "frame": frame,
                "time": (frame - period_start) / metadata["frame_rate"],
            }
            for value, player_group in zip(player_values, player_groups):
                values = value.split(",")
                channel_refs = player_group.findall(".//PlayerChannelRef")
                if len(values) != len(channel_refs):
                    raise ValueError(
                        f"Tracking row {line_number} has {len(values)} coordinate "
                        f"values; metadata specifies {len(channel_refs)}"
                    )
                for coordinate_value, channel_ref in zip(values, channel_refs):
                    player_channel = metadata["player_channels"].get(
                        channel_ref.get("playerChannelId")
                    )
                    if player_channel is None:
                        continue
                    player_id, channel_id = player_channel
                    player = metadata["players"].get(player_id)
                    if player is None or channel_id not in {"x", "y"}:
                        continue
                    team = metadata["teams"].get(player["team_id"])
                    if team is None:
                        continue
                    player_name = player["name"]
                    side = team["side"]
                    if player_name not in players[side]:
                        players[side].append(player_name)
                    try:
                        coordinate = (
                            float(coordinate_value)
                            if coordinate_value and coordinate_value.lower() != "nan"
                            else np.nan
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"Invalid player coordinate on line {line_number}"
                        ) from error
                    row[f"{team['name']}_{player_name}_{channel_id}"] = coordinate
            rows.append(row)

    if not rows:
        raise ValueError(f"No tracking frames were read from {tracking_path}")
    tracking = pd.DataFrame(rows).dropna(subset=["period", "time"])
    tracking = tracking.sort_values(["period", "time"], kind="stable")
    return tracking.reset_index(drop=True), {
        metadata["teams"][team_id]["name"]: players[metadata["teams"][team_id]["side"]]
        for team_id in metadata["teams"]
    }


def infer_attack_directions(events: pd.DataFrame) -> dict[tuple[str, int], bool]:
    """Infer rightward attacks from shot locations, then use period/team symmetry."""
    directions: dict[tuple[str, int], bool] = {}
    if "attack_right" in events:
        explicit = events.dropna(subset=["Period", "attack_right"])
        for (team, period), group in explicit.groupby(["Team", "Period"]):
            value = group["attack_right"].iloc[0]
            if isinstance(value, str):
                directions[(str(team), int(period))] = value.strip().lower() in {
                    "true",
                    "1",
                    "yes",
                }
            else:
                directions[(str(team), int(period))] = bool(value)
    shots = events[
        events["Type"].astype(str).str.upper().eq("SHOT")
        & events["Start X"].notna()
        & events["Period"].notna()
    ]
    for (team, period), group in shots.groupby(["Team", "Period"]):
        if (str(team), int(period)) in directions:
            continue
        median_x = float(group["Start X"].median())
        directions[(str(team), int(period))] = median_x >= 0.5

    periods = sorted(int(value) for value in events["Period"].dropna().unique())
    teams = [str(value) for value in events["Team"].dropna().unique()]
    for period in periods:
        for team in teams:
            key = (team, period)
            if key in directions:
                continue
            opponent = next((name for name in teams if name != team), None)
            other_key = (opponent, period) if opponent else None
            if other_key in directions:
                directions[key] = not directions[other_key]
                continue
            previous_period = (team, period - 1)
            if previous_period in directions:
                directions[key] = not directions[previous_period]
                continue
            directions[key] = (team.lower() == "home") != (period % 2 == 0)
    return directions


def _orient(x: float, y: float, attack_right: bool) -> tuple[float, float]:
    x_m = x * PITCH_LENGTH
    y_m = y * PITCH_WIDTH
    if attack_right:
        return x_m, y_m
    return PITCH_LENGTH - x_m, PITCH_WIDTH - y_m


def _nearest_row(
    by_period: dict[int, tuple[np.ndarray, pd.DataFrame]],
    period: int,
    time: float,
) -> tuple[pd.Series | None, float]:
    period_data = by_period.get(period)
    if period_data is None:
        return None, math.inf
    times, rows = period_data
    position = int(np.searchsorted(times, time))
    choices = [index for index in (position - 1, position) if 0 <= index < len(times)]
    if not choices:
        return None, math.inf
    nearest = min(choices, key=lambda index: abs(times[index] - time))
    return rows.iloc[nearest], abs(float(times[nearest]) - time)


def _row_position(
    row: pd.Series,
    side: str,
    player_id: str,
    attack_right: bool,
) -> tuple[float, float] | None:
    x = finite_number(row.get(f"{side}_{player_id}_x"))
    y = finite_number(row.get(f"{side}_{player_id}_y"))
    if x is None or y is None:
        return None
    return _orient(x, y, attack_right)


def tracking_features(
    row: pd.Series,
    previous_row: pd.Series | None,
    *,
    team: str,
    player_id: str,
    attack_right: bool,
    players: dict[str, list[str]],
    delta_seconds: float | None,
    header: bool = False,
) -> dict[str, float]:
    side = team if team in players else ("Home" if team.lower() == "home" else "Away")
    opponent = next(
        (name for name in players if name != side),
        "Away" if side == "Home" else "Home",
    )
    shooter = _row_position(row, side, player_id, attack_right)
    if shooter is None:
        raise ValueError(f"Missing tracked position for {team} {player_id}")
    x, y = shooter

    defenders = []
    for defender_id in players[opponent]:
        position = _row_position(row, opponent, defender_id, attack_right)
        if position is not None:
            defenders.append(position)
    if not defenders:
        raise ValueError(f"No defender coordinates available for {team} at this frame")

    distance, angle = shot_geometry(
        x,
        y,
        goal_x=PITCH_LENGTH,
        goal_y=GOAL_Y,
        goal_width=GOAL_WIDTH,
    )
    distances = [math.hypot(dx - x, dy - y) for dx, dy in defenders]
    lane_targets = np.linspace(GOAL_Y - GOAL_WIDTH / 2, GOAL_Y + GOAL_WIDTH / 2, 5)
    blocked = [
        any(
            point_to_segment_distance(dx, dy, x, y, PITCH_LENGTH, float(target)) < 1.5
            for dx, dy in defenders
        )
        for target in lane_targets
    ]
    goalkeeper = max(defenders, key=lambda position: position[0])

    player_speed = math.nan
    if previous_row is not None and delta_seconds and delta_seconds > 0:
        prior = _row_position(previous_row, side, player_id, attack_right)
        if prior is not None:
            player_speed = math.hypot(x - prior[0], y - prior[1]) / delta_seconds

    return {
        "x_attacking": x,
        "y_attacking": y,
        "distance_to_goal": distance,
        "shot_angle": angle,
        "lateral_offset": abs(y - GOAL_Y),
        "nearest_defender_distance": min(distances),
        "defenders_within_2m": float(sum(value <= 2.0 for value in distances)),
        "defenders_within_5m": float(sum(value <= 5.0 for value in distances)),
        "defenders_in_lane": float(
            sum(
                point_to_segment_distance(dx, dy, x, y, PITCH_LENGTH, GOAL_Y) <= 1.5
                for dx, dy in defenders
            )
        ),
        "open_goal_width": GOAL_WIDTH * (len(blocked) - sum(blocked)) / len(blocked),
        "blocked_goal_width": GOAL_WIDTH * sum(blocked) / len(blocked),
        "left_lane_open": float(not any(blocked[:2])),
        "centre_lane_open": float(not blocked[2]),
        "right_lane_open": float(not any(blocked[3:])),
        "goalkeeper_proxy_distance": math.hypot(
            goalkeeper[0] - x, goalkeeper[1] - y
        ),
        "player_speed": player_speed,
        "header": float(header),
    }


def engineer_game_features(
    events: pd.DataFrame,
    tracking: pd.DataFrame,
    players: dict[str, list[str]],
    *,
    match_id: str,
    max_frame_distance_seconds: float = TRACKING_TOLERANCE_SECONDS,
    shot_event_ids: set[str] | None = None,
    nonshot_candidates: list[dict[str, Any]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    directions = infer_attack_directions(events)
    by_period = {
        int(period): (group["time"].to_numpy(), group.reset_index(drop=True))
        for period, group in tracking.groupby("period")
    }
    tracking_rows: list[dict[str, Any]] = []
    nonshot_rows: list[dict[str, Any]] = []

    shots = events[events["Type"].astype(str).str.upper().eq("SHOT")]
    if shot_event_ids is not None:
        shots = shots[shots["event_id"].astype(str).isin(shot_event_ids)]
    for _, event in shots.iterrows():
        period = int(event["Period"])
        team = str(event["Team"])
        player_id = str(event["From"])
        timestamp = finite_number(event["Start Time [s]"])
        if timestamp is None or player_id in ("", "nan", "None"):
            continue
        row, error = _nearest_row(by_period, period, timestamp)
        if row is None or error > max_frame_distance_seconds:
            continue
        attack_right = directions[(team, period)]
        previous, previous_error = _nearest_row(by_period, period, timestamp - 0.2)
        delta = timestamp - float(previous["time"]) if (
            previous is not None and previous_error <= max_frame_distance_seconds
        ) else None
        start_x = finite_number(event.get("Start X"))
        start_y = finite_number(event.get("Start Y"))
        end_x = finite_number(event.get("End X"))
        end_y = finite_number(event.get("End Y"))
        shot_end_x, shot_end_y = (
            _orient(end_x, end_y, attack_right)
            if end_x is not None and end_y is not None
            else (None, None)
        )
        header = "HEAD" in str(event.get("Subtype", "")).upper()
        try:
            features = tracking_features(
                row,
                previous,
                team=team,
                player_id=player_id,
                attack_right=attack_right,
                players=players,
                delta_seconds=delta,
                header=header,
            )
        except ValueError:
            continue
        subtype = str(event.get("Subtype", "")).upper()
        is_penalty = "PENALTY" in subtype or "PENALTY" in str(event.get("Type", "")).upper()
        if is_penalty:
            continue
        tracking_rows.append(
            {
                **features,
                "match_id": match_id,
                "event_id": str(event["event_id"]),
                "player_id": player_id,
                "team": team,
                "period": period,
                "timestamp": timestamp,
                "shot_outcome": str(event.get("Subtype", "")).strip() or "Unknown",
                "goal": int("GOAL" in subtype and "OWN" not in subtype),
                "start_x_event": start_x,
                "start_y_event": start_y,
                "shot_end_x": shot_end_x,
                "shot_end_y": shot_end_y,
                "attack_direction_inferred": True,
            }
        )

    candidates = (
        nonshot_candidates
        if nonshot_candidates is not None
        else _nonshot_candidates(events)
    )
    for candidate in candidates:
        period = int(candidate["period"])
        team = candidate["team"]
        player_id = candidate["player_id"]
        base_time = candidate["timestamp"]
        attack_right = directions[(team, period)]
        for offset in (0.0, 0.4, 0.8):
            timestamp = base_time + offset
            row, error = _nearest_row(by_period, period, timestamp)
            if row is None or error > max_frame_distance_seconds:
                continue
            if offset and _possession_interrupted(
                events, team, player_id, base_time, timestamp
            ):
                break
            previous, previous_error = _nearest_row(by_period, period, timestamp - 0.2)
            delta = timestamp - float(previous["time"]) if (
                previous is not None and previous_error <= max_frame_distance_seconds
            ) else None
            try:
                features = tracking_features(
                    row,
                    previous,
                    team=team,
                    player_id=player_id,
                    attack_right=attack_right,
                    players=players,
                    delta_seconds=delta,
                )
            except ValueError:
                continue
            if features["distance_to_goal"] > 30.0:
                continue
            nonshot_rows.append(
                {
                    **features,
                    "match_id": match_id,
                    "event_id": candidate["event_id"],
                    "possession_id": candidate["possession_id"],
                    "player_id": player_id,
                    "team": team,
                    "period": period,
                    "timestamp": timestamp,
                    "sample_offset_seconds": offset,
                    "action_after": candidate["action_after"],
                    "actual_shot": 0,
                    "attack_direction_inferred": True,
                }
            )
    return pd.DataFrame(tracking_rows), pd.DataFrame(nonshot_rows)


def _nonshot_candidates(events: pd.DataFrame) -> list[dict[str, Any]]:
    if "match_id" in events and events["match_id"].nunique(dropna=True) > 1:
        candidates = []
        for _, match_events in events.groupby("match_id", dropna=False, sort=False):
            candidates.extend(_nonshot_candidates(match_events))
        return candidates

    ordered = events.sort_values(["Period", "Start Time [s]"], kind="stable")
    directions = infer_attack_directions(events)
    possession_ids: dict[Any, str] = {}
    current_period: int | None = None
    current_team: str | None = None
    possession_number = 0
    match_id = str(events["match_id"].iloc[0]) if "match_id" in events and not events.empty else "match"
    for event_index, event in ordered.iterrows():
        period = int(event["Period"])
        team = str(event["Team"])
        if period != current_period:
            current_period = period
            current_team = None
            possession_number = 0
        if team != current_team:
            possession_number += 1
            current_team = team
        possession_ids[event_index] = (
            f"{match_id}_{period}_{possession_number}"
        )

    candidates: list[dict[str, Any]] = []
    for index, event in ordered.iterrows():
        event_type = str(event.get("Type", "")).upper()
        if event_type == "PASS":
            player_id = str(event.get("To", ""))
            timestamp = finite_number(event.get("End Time [s]"))
        elif event_type in {"RECOVERY", "CARRY"}:
            player_id = str(event.get("From", ""))
            timestamp = finite_number(event.get("Start Time [s]"))
        else:
            continue
        if not player_id or player_id.lower() in {"nan", "none"} or timestamp is None:
            continue
        team = str(event.get("Team", ""))
        period = finite_number(event.get("Period"))
        if not team or period is None:
            continue
        x_value = finite_number(
            event.get("End X") if event_type == "PASS" else event.get("Start X")
        )
        y_value = finite_number(
            event.get("End Y") if event_type == "PASS" else event.get("Start Y")
        )
        if x_value is None or y_value is None:
            continue
        attack_right = directions[(team, int(period))]
        x_metres = x_value * PITCH_LENGTH
        y_metres = y_value * PITCH_WIDTH
        if not attack_right:
            x_metres = PITCH_LENGTH - x_metres
            y_metres = PITCH_WIDTH - y_metres
        candidate_distance = math.hypot(
            PITCH_LENGTH - x_metres, GOAL_Y - y_metres
        )
        if candidate_distance > 30.0:
            continue
        next_events = ordered[
            (ordered["Period"] == period)
            & (ordered["Start Time [s]"] > timestamp)
            & (ordered["Team"].astype(str) == team)
        ]
        action_after = (
            str(next_events.iloc[0]["Type"]) if not next_events.empty else "unknown"
        )
        candidates.append(
            {
                "event_id": str(event.get("event_id", index)),
                "possession_id": possession_ids[index],
                "player_id": player_id,
                "team": team,
                "period": int(period),
                "timestamp": timestamp,
                "action_after": action_after,
                "candidate_distance_to_goal": candidate_distance,
            }
        )
    return candidates


def _possession_interrupted(
    events: pd.DataFrame,
    team: str,
    player_id: str,
    start_time: float,
    sample_time: float,
) -> bool:
    intervening = events[
        (events["Start Time [s]"] > start_time)
        & (events["Start Time [s]"] <= sample_time)
        & (events["Type"].astype(str).str.upper().isin(
            ["SHOT", "PASS", "BALL LOST", "BALL OUT", "RECOVERY", "CARRY"]
        ))
    ]
    if intervening.empty:
        return False
    first = intervening.sort_values("Start Time [s]", kind="stable").iloc[0]
    event_type = str(first["Type"]).upper()
    return str(first["Team"]) != team or event_type in {
        "SHOT",
        "PASS",
        "BALL LOST",
        "BALL OUT",
        "RECOVERY",
    }
