"""Streamlit dashboard for model validation and opportunity-ranking outputs."""

from __future__ import annotations

import base64
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit_plotly_events import plotly_events

from scripts.pipeline_utils import (
    mirror_team_shot_x,
    selected_row_from_plot_events,
    shot_outcome_class,
)
from scripts.model_scoring import score_shots
from scripts.soccerdata_live import (
    available_fixture_dates,
    fixtures_for_date,
    make_whoscored_reader,
    normalize_whoscored_fouls,
    normalize_whoscored_passes,
    normalize_whoscored_shots,
    normalize_whoscored_touches,
    season_start_year,
)

ROOT = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "outputs" / "reports"
RANKINGS = ROOT / "outputs" / "player_rankings"
SHOT_MAPS = ROOT / "outputs" / "shot_maps"
TEAM_PALETTE = ("#4dabf7", "#ff922b", "#51cf66", "#f06595")
TEAM_COLOR_OVERRIDES = {
    "england": "#ffffff",
    "france": "#2f6fff",
    "hull city": "#f28800",
    "nottingham forest": "#c8102e",
}


def _json_plotly_value(value: Any) -> Any:
    if isinstance(value, dict):
        if {"dtype", "bdata"}.issubset(value):
            array = np.frombuffer(
                base64.b64decode(value["bdata"]), dtype=np.dtype(value["dtype"])
            )
            shape = value.get("shape")
            if shape:
                dimensions = (
                    tuple(int(part) for part in shape.split(","))
                    if isinstance(shape, str)
                    else tuple(shape)
                )
                array = array.reshape(dimensions)
            return array.tolist()
        return {key: _json_plotly_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_plotly_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


class _PlotlyEventsFigure:
    def __init__(self, figure: go.Figure) -> None:
        self.figure = figure

    def to_json(self) -> str:
        # The event component's bundled Plotly.js expects regular JSON arrays.
        payload = _json_plotly_value(self.figure.to_plotly_json())
        payload["frames"] = []
        payload["config"] = {"responsive": True}
        return json.dumps(payload)


def _event_points(value: object) -> list[dict[str, object]]:
    if isinstance(value, str):
        value = json.loads(value)
    if value is None:
        return []
    if not isinstance(value, list):
        raise TypeError("Plot hover state must be a list of point events.")
    return value


def _shot_outcome_text(shot: pd.Series) -> str:
    outcome = shot.get("shot_outcome")
    if pd.isna(outcome) or not str(outcome).strip():
        return "Unknown"
    return str(outcome)


def _goal_mouth_figure(
    shot: pd.Series,
    *,
    team_color: str,
    pitch_width: float,
    pitch_type: str,
    mirror_lateral: bool,
) -> go.Figure:
    goal_width = 8.0 if pitch_type == "statsbomb" else 7.32
    goal_height = 8.0 if pitch_type == "statsbomb" else 2.44
    goal_half_width = 1.5
    figure = go.Figure()
    figure.add_shape(
        type="rect",
        x0=-goal_half_width,
        x1=goal_half_width,
        y0=0,
        y1=1,
        line={"color": "#ffffff", "width": 3},
        fillcolor="rgba(255,255,255,0.06)",
        layer="below",
    )
    net_line = {"color": "rgba(248,249,250,0.4)", "width": 1}
    for fraction in (0.25, 0.5, 0.75):
        x = -goal_half_width + 3 * fraction
        figure.add_shape(
            type="line", x0=x, x1=x, y0=0, y1=1, line=net_line, layer="below"
        )
        figure.add_shape(
            type="line",
            x0=-goal_half_width,
            x1=goal_half_width,
            y0=fraction,
            y1=fraction,
            line=net_line,
            layer="below",
        )

    outcome = _shot_outcome_text(shot)
    marker_class = shot.get("marker_class")
    endpoint_y = shot.get("goal_position_y")
    endpoint_label = "goal-mouth target"
    if pd.isna(endpoint_y):
        endpoint_y = shot.get("shot_end_y")
        endpoint_label = "recorded endpoint"
    endpoint_z = shot.get("shot_end_z")
    target_x = None
    target_y = None
    height_recorded = pd.notna(endpoint_z)
    if marker_class != "blocked" and pd.notna(endpoint_y):
        lateral_position = float(endpoint_y)
        if mirror_lateral:
            lateral_position = pitch_width - lateral_position
        target_x = (lateral_position - pitch_width / 2) * 3 / goal_width
        target_y = (
            float(endpoint_z) / goal_height if height_recorded else 0.02
        )
        figure.add_trace(
            go.Scatter(
                x=[target_x],
                y=[target_y],
                mode="markers+text",
                marker={
                    "symbol": "circle",
                    "size": 20,
                    "color": team_color,
                    "line": {"color": "#ffffff", "width": 1.5},
                },
                text=["⚽"],
                textposition="middle center",
                textfont={"size": 12},
                hovertemplate=(
                    f"{endpoint_label.title()}<extra></extra>"
                    if height_recorded
                    else f"{endpoint_label.title()}; height not captured<extra></extra>"
                ),
                showlegend=False,
            )
        )

    if marker_class == "blocked":
        title = "Blocked before reaching the goal"
    elif target_x is None:
        title = "Recorded endpoint unavailable"
    else:
        title = f"{outcome} — {endpoint_label}"
    x_extent = max(2.0, abs(target_x) + 0.15) if target_x is not None else 2.0
    y_min = min(-0.15, target_y - 0.1) if target_y is not None else -0.15
    y_max = max(1.2, target_y + 0.1) if target_y is not None else 1.2
    figure.update_layout(
        title={"text": title, "font": {"size": 15, "color": "#ffffff"}},
        height=250,
        margin={"l": 8, "r": 8, "t": 42, "b": 8},
        plot_bgcolor="#173b2b",
        paper_bgcolor="#173b2b",
        font={"color": "#ffffff"},
        showlegend=False,
        xaxis={
            "range": [-x_extent, x_extent],
            "visible": False,
            "constrain": "domain",
        },
        yaxis={
            "range": [y_min, y_max],
            "visible": False,
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
        },
    )
    return figure


@st.cache_resource
def _whoscored_lock() -> Lock:
    return Lock()


@contextmanager
def _whoscored_session():
    """Serialise WhoScored scraping, but give up instead of waiting forever."""
    lock = _whoscored_lock()
    if not lock.acquire(timeout=120):
        raise ConnectionError(
            "WhoScored is busy, or an earlier request is stuck. Restart the "
            "app and try again."
        )
    try:
        yield
    finally:
        lock.release()


@st.cache_resource
def _whoscored_reader(season: int):
    return make_whoscored_reader(season)


@st.cache_data(
    ttl=21600,
    show_spinner="Loading the WhoScored Premier League fixture schedule...",
)
def _load_whoscored_schedule(season: int) -> pd.DataFrame:
    with _whoscored_session():
        schedule = _whoscored_reader(season).read_schedule(force_cache=True)
    return schedule.reset_index()


@st.cache_data(ttl=45, show_spinner=False)
def _load_live_whoscored_events(season: int, game_id: int) -> pd.DataFrame:
    with _whoscored_session():
        return _whoscored_reader(season).read_events(
            match_id=game_id,
            force_cache=True,
            live=True,
            output_fmt="events",
        )


@st.cache_data(ttl=21600, show_spinner=False)
def _load_archived_whoscored_events(season: int, game_id: int) -> pd.DataFrame:
    with _whoscored_session():
        return _whoscored_reader(season).read_events(
            match_id=game_id,
            force_cache=True,
            live=False,
            output_fmt="events",
        )


def _load_whoscored_events(
    season: int, game_id: int, *, live: bool
) -> pd.DataFrame:
    if live:
        return _load_live_whoscored_events(season, game_id)
    return _load_archived_whoscored_events(season, game_id)


def _is_live_fixture(fixture: pd.Series) -> bool:
    elapsed = str(fixture.get("elapsed", "")).strip().upper()
    status = pd.to_numeric(
        pd.Series([fixture.get("status")]), errors="coerce"
    ).iloc[0]
    has_minute = elapsed.endswith("'") and any(
        character.isdigit() for character in elapsed
    )
    return (
        (pd.notna(status) and int(status) in {2, 3, 4, 5})
        or elapsed in {"HT", "ET", "PEN"}
        or has_minute
    )


def _score_display(value: object) -> str:
    score = pd.to_numeric(value, errors="coerce")
    return str(int(score)) if pd.notna(score) else "–"


def _event_label(value: object, fallback: str) -> str:
    if value is None or pd.isna(value) or not str(value).strip():
        return fallback
    return str(value)


def _base_pitch_figure() -> go.Figure:
    pitch_length = 120.0
    pitch_width = 80.0
    pitch_line = {"color": "#f8f9fa", "width": 2}
    figure = go.Figure()
    figure.add_shape(
        type="rect",
        x0=0,
        y0=0,
        x1=pitch_length,
        y1=pitch_width,
        line=pitch_line,
        fillcolor="rgba(0,0,0,0)",
    )
    figure.add_shape(
        type="line",
        x0=pitch_length / 2,
        y0=0,
        x1=pitch_length / 2,
        y1=pitch_width,
        line=pitch_line,
    )
    centre_radius = pitch_width * 0.115
    figure.add_shape(
        type="circle",
        x0=pitch_length / 2 - centre_radius,
        y0=pitch_width / 2 - centre_radius,
        x1=pitch_length / 2 + centre_radius,
        y1=pitch_width / 2 + centre_radius,
        line=pitch_line,
    )
    for x0, x1 in ((0, 18), (pitch_length - 18, pitch_length)):
        figure.add_shape(
            type="rect",
            x0=x0,
            y0=pitch_width * 0.225,
            x1=x1,
            y1=pitch_width * 0.775,
            line=pitch_line,
            fillcolor="rgba(0,0,0,0)",
        )
    for x0, x1 in ((0, 6), (pitch_length - 6, pitch_length)):
        figure.add_shape(
            type="rect",
            x0=x0,
            y0=pitch_width * 0.36,
            x1=x1,
            y1=pitch_width * 0.64,
            line=pitch_line,
            fillcolor="rgba(0,0,0,0)",
        )
    return figure


def _finish_pitch_figure(figure: go.Figure) -> go.Figure:
    figure.update_layout(
        height=570,
        margin={"l": 8, "r": 8, "t": 12, "b": 8},
        plot_bgcolor="#173b2b",
        paper_bgcolor="#173b2b",
        xaxis={
            "range": [-3, 123],
            "visible": False,
            "constrain": "domain",
        },
        yaxis={
            "range": [0, 80],
            "visible": False,
            "scaleanchor": "x",
            "scaleratio": 1,
            "constrain": "domain",
        },
        showlegend=False,
    )
    return figure


def _live_pitch_figure(
    shots: pd.DataFrame, *, home_team: str, away_team: str
) -> go.Figure:
    pitch_length = 120.0
    plot_data = shots.dropna(subset=["x", "y", "model_xg"]).copy()
    plot_data["plot_x"] = pd.to_numeric(plot_data["x"], errors="coerce")
    plot_data["plot_x"] = plot_data["plot_x"].where(
        plot_data["team"] != away_team,
        pitch_length - plot_data["plot_x"],
    )
    plot_data["plot_y"] = pd.to_numeric(plot_data["y"], errors="coerce")
    plot_data["is_goal"] = (
        pd.to_numeric(plot_data["goal"], errors="coerce").fillna(0).astype(bool)
    )
    plot_data["marker_class"] = plot_data["shot_outcome"].map(shot_outcome_class)
    plot_data.loc[plot_data["is_goal"], "marker_class"] = "goal"
    plot_data["player_display"] = plot_data["player_name"].fillna(
        plot_data["player_id"]
    )
    plot_data["hover_text"] = plot_data.apply(
        lambda shot: (
            f"<b>{shot['player_display']}</b><br>{shot['team']}<br>"
            f"{shot['timestamp'] or ''} — {shot['shot_outcome']}<br>"
            f"Model xG: {float(shot['model_xg']):.2f}"
        ),
        axis=1,
    )

    teams = [home_team, away_team]
    team_colors = {
        team: TEAM_COLOR_OVERRIDES.get(
            team.strip().casefold(), TEAM_PALETTE[index % len(TEAM_PALETTE)]
        )
        for index, team in enumerate(teams)
    }
    figure = _base_pitch_figure()

    categories = (
        ("off_target", "Off target", "circle-open"),
        ("on_target", "On target", "circle"),
        ("blocked", "Blocked", "diamond"),
        ("other", "Other", "circle"),
    )
    for category, label, symbol in categories:
        rows = plot_data[plot_data["marker_class"] == category]
        if rows.empty:
            continue
        figure.add_trace(
            go.Scatter(
                x=rows["plot_x"],
                y=rows["plot_y"],
                mode="markers",
                marker={
                    "symbol": symbol,
                    "size": 18 if category == "off_target" else 16,
                    "color": rows["team"].map(team_colors).tolist(),
                    "line": {
                        "color": (
                            rows["team"].map(team_colors).tolist()
                            if category == "off_target"
                            else "#132a20"
                        ),
                        "width": 3 if category == "off_target" else 1,
                    },
                },
                text=rows["hover_text"],
                hovertemplate="%{text}<extra></extra>",
                name=label,
                showlegend=False,
            )
        )

    goals = plot_data[plot_data["marker_class"] == "goal"]
    if not goals.empty:
        figure.add_trace(
            go.Scatter(
                x=goals["plot_x"],
                y=goals["plot_y"],
                mode="markers+text",
                text=["⚽"] * len(goals),
                textfont={"size": 16},
                marker={
                    "symbol": "circle",
                    "size": 23,
                    "color": goals["team"].map(team_colors).tolist(),
                    "line": {"color": "#132a20", "width": 1},
                },
                hovertext=goals["hover_text"],
                hovertemplate="%{hovertext}<extra></extra>",
                showlegend=False,
            )
        )

    return _finish_pitch_figure(figure)


def _pass_map_figure(
    passes: pd.DataFrame, *, away_team: str
) -> go.Figure:
    pitch_length = 120.0
    plot_data = passes.dropna(subset=["x", "y", "end_x", "end_y"]).copy()
    plot_data["plot_x"] = pd.to_numeric(plot_data["x"], errors="coerce")
    plot_data["plot_end_x"] = pd.to_numeric(plot_data["end_x"], errors="coerce")
    away_passes = plot_data["team"] == away_team
    plot_data.loc[away_passes, "plot_x"] = (
        pitch_length - plot_data.loc[away_passes, "plot_x"]
    )
    plot_data.loc[away_passes, "plot_end_x"] = (
        pitch_length - plot_data.loc[away_passes, "plot_end_x"]
    )
    plot_data["plot_y"] = pd.to_numeric(plot_data["y"], errors="coerce")
    plot_data["plot_end_y"] = pd.to_numeric(plot_data["end_y"], errors="coerce")
    plot_data = plot_data.dropna(
        subset=["plot_x", "plot_y", "plot_end_x", "plot_end_y"]
    )
    plot_data["pass_color"] = plot_data["outcome"].astype(str).str.casefold().map(
        {"successful": "#51cf66", "unsuccessful": "#ff6b6b"}
    ).fillna("#ced4da")
    plot_data["hover_text"] = plot_data.apply(
        lambda row: (
            f"<b>{_event_label(row['player'], 'Unknown player')}</b><br>"
            f"{row['team']}<br>{row['timestamp']} · "
            f"{_event_label(row['outcome'], 'Outcome unavailable')}"
        ),
        axis=1,
    )

    figure = _base_pitch_figure()
    for _, row in plot_data.iterrows():
        figure.add_annotation(
            x=row["plot_end_x"],
            y=row["plot_end_y"],
            ax=row["plot_x"],
            ay=row["plot_y"],
            xref="x",
            yref="y",
            axref="x",
            ayref="y",
            text="",
            showarrow=True,
            arrowhead=2,
            arrowsize=1,
            arrowwidth=1.5,
            arrowcolor=row["pass_color"],
        )
    if not plot_data.empty:
        figure.add_trace(
            go.Scatter(
                x=plot_data["plot_x"],
                y=plot_data["plot_y"],
                mode="markers",
                marker={
                    "size": 7,
                    "color": plot_data["pass_color"].tolist(),
                    "line": {"color": "#132a20", "width": 1},
                },
                text=plot_data["hover_text"],
                hovertemplate="%{text}<extra></extra>",
                showlegend=False,
            )
        )
    return _finish_pitch_figure(figure)


def _foul_map_figure(
    fouls: pd.DataFrame, *, home_team: str, away_team: str
) -> go.Figure:
    pitch_length = 120.0
    plot_data = fouls.dropna(subset=["x", "y"]).copy()
    plot_data["plot_x"] = pd.to_numeric(plot_data["x"], errors="coerce")
    away_fouls = plot_data["team"] == away_team
    plot_data.loc[away_fouls, "plot_x"] = (
        pitch_length - plot_data.loc[away_fouls, "plot_x"]
    )
    plot_data["plot_y"] = pd.to_numeric(plot_data["y"], errors="coerce")
    plot_data = plot_data.dropna(subset=["plot_x", "plot_y"])
    team_colors = {
        home_team: TEAM_COLOR_OVERRIDES.get(
            home_team.strip().casefold(), TEAM_PALETTE[0]
        ),
        away_team: TEAM_COLOR_OVERRIDES.get(
            away_team.strip().casefold(), TEAM_PALETTE[1]
        ),
    }

    figure = _base_pitch_figure()
    for team in (home_team, away_team):
        rows = plot_data[plot_data["team"] == team]
        if rows.empty:
            continue

        def foul_hover_text(row: pd.Series) -> str:
            card = _event_label(row["card_type"], "")
            card_text = f" · {card}" if card else ""
            fouled_player = _event_label(
                row["fouled_player"], "Fouled player unavailable"
            )
            fouled_team = _event_label(row["fouled_team"], "")
            fouled_text = (
                f"{fouled_player} ({fouled_team})"
                if fouled_team
                else fouled_player
            )
            return (
                f"<b>Foul committed by: "
                f"{_event_label(row['player'], 'Unknown player')}</b><br>"
                f"{team}<br>Fouled player: {fouled_text}<br>"
                f"{row['timestamp']}{card_text}"
            )

        hover_text = rows.apply(
            foul_hover_text,
            axis=1,
        )
        figure.add_trace(
            go.Scatter(
                x=rows["plot_x"],
                y=rows["plot_y"],
                mode="markers",
                marker={
                    "symbol": "x",
                    "size": 12,
                    "color": team_colors[team],
                    "line": {"width": 2},
                },
                text=hover_text,
                hovertemplate="%{text}<extra></extra>",
                name=team,
                showlegend=False,
            )
        )
    return _finish_pitch_figure(figure)


def _touch_map_figure(
    touches: pd.DataFrame, *, away_team: str
) -> go.Figure:
    pitch_length = 120.0
    plot_data = touches.dropna(subset=["x", "y"]).copy()
    plot_data["plot_x"] = pd.to_numeric(plot_data["x"], errors="coerce")
    away_touches = plot_data["team"] == away_team
    plot_data.loc[away_touches, "plot_x"] = (
        pitch_length - plot_data.loc[away_touches, "plot_x"]
    )
    plot_data["plot_y"] = pd.to_numeric(plot_data["y"], errors="coerce")
    plot_data = plot_data.dropna(subset=["plot_x", "plot_y"])
    teams = plot_data["team"].dropna().unique()
    team_colors = {
        team: TEAM_COLOR_OVERRIDES.get(
            str(team).strip().casefold(),
            TEAM_PALETTE[index % len(TEAM_PALETTE)],
        )
        for index, team in enumerate(teams)
    }
    plot_data["hover_text"] = plot_data.apply(
        lambda row: (
            f"<b>{_event_label(row['player'], 'Unknown player')}</b><br>"
            f"{row['team']}<br>{row['timestamp']} · "
            f"{_event_label(row['event_type'], 'Action')}"
        ),
        axis=1,
    )

    figure = _base_pitch_figure()
    for team in teams:
        rows = plot_data[plot_data["team"] == team]
        figure.add_trace(
            go.Scatter(
                x=rows["plot_x"],
                y=rows["plot_y"],
                mode="markers",
                marker={
                    "size": 9,
                    "color": team_colors[team],
                    "opacity": 0.75,
                    "line": {"color": "#132a20", "width": 1},
                },
                text=rows["hover_text"],
                hovertemplate="%{text}<extra></extra>",
                name=str(team),
                showlegend=False,
            )
        )
    return _finish_pitch_figure(figure)


st.set_page_config(page_title="xSO Model", layout="wide")
st.title("Expected Shooting Opportunity (xSO)")
st.caption(
    "StatsBomb event-based xG and Metrica tracking-based counterfactual xG are "
    "shown separately; these sources are not pooled. StatsBomb matches show both "
    "our model estimate and StatsBomb's supplied xG for comparison."
)

tab_live, tab_shots, tab_opportunities, tab_validation = st.tabs(
    ["Live matches", "Shots & pitch", "Non-shot opportunities", "Validation"]
)

with tab_live:
    st.toggle(
        "Load live matches from WhoScored",
        key="load_live_matches",
        help=(
            "Off by default so the other tabs open instantly. The first load "
            "starts Chrome and can take a few minutes."
        ),
    )

    @st.fragment(run_every="60s")
    def render_live_matches() -> None:
        if not st.session_state.get("load_live_matches"):
            st.info(
                "Live matches are switched off so the rest of the dashboard "
                "loads quickly. Turn on the switch above to fetch fixtures "
                "from WhoScored."
            )
            return
        st.caption(
            "Choose a match date to browse this Premier League season. Today's "
            "match events refresh every 60 seconds; earlier matches use archived "
            "event data."
        )
        now_utc = datetime.now(timezone.utc)
        season = season_start_year(now_utc.date())
        try:
            schedule = _load_whoscored_schedule(season)
            match_dates = available_fixture_dates(schedule)
        except (ConnectionError, OSError, ValueError, TypeError, KeyError) as error:
            st.error(f"Could not load the WhoScored fixture schedule: {error}")
            return

        if not match_dates:
            st.info("No Premier League match dates are available for this season.")
            return

        if now_utc.date() in match_dates:
            default_date = now_utc.date()
        else:
            past_dates = [
                match_date for match_date in match_dates
                if match_date < now_utc.date()
            ]
            default_date = past_dates[-1] if past_dates else match_dates[0]
        selected_date = st.selectbox(
            "Match date",
            match_dates,
            index=match_dates.index(default_date),
            format_func=lambda match_date: match_date.strftime("%A, %d %B %Y"),
            key=f"whoscored_match_date_{season}",
        )
        try:
            fixtures = fixtures_for_date(schedule, selected_date)
        except (ValueError, TypeError, KeyError) as error:
            st.error(f"Could not load fixtures for the selected date: {error}")
            return
        if fixtures.empty:
            st.info("There are no Premier League fixtures on this date.")
            return
        fixtures = fixtures.sort_values("date").reset_index(drop=True)
        fixtures["game_id"] = pd.to_numeric(
            fixtures["game_id"], errors="raise"
        ).astype(int)
        fixture_by_id = {
            int(fixture["game_id"]): fixture
            for _, fixture in fixtures.iterrows()
        }
        live_ids = [
            game_id
            for game_id, fixture in fixture_by_id.items()
            if selected_date == now_utc.date() and _is_live_fixture(fixture)
        ]
        if live_ids:
            default_match_id = live_ids[0]
        else:
            kickoff = pd.to_datetime(fixtures["date"], utc=True, errors="coerce")
            default_match_id = int(
                fixtures.loc[
                    (kickoff - pd.Timestamp(now_utc)).abs().idxmin(),
                    "game_id",
                ]
            )
        selected_match_id = st.selectbox(
            "Premier League match",
            list(fixture_by_id),
            index=list(fixture_by_id).index(default_match_id),
            format_func=lambda game_id: (
                f"{fixture_by_id[game_id]['home_team']} "
                f"{_score_display(fixture_by_id[game_id].get('home_score'))}–"
                f"{_score_display(fixture_by_id[game_id].get('away_score'))} "
                f"{fixture_by_id[game_id]['away_team']} · "
                f"{fixture_by_id[game_id].get('elapsed') or 'Scheduled'}"
            ),
            key=f"soccerdata_match_{selected_date.isoformat()}",
        )
        fixture = fixture_by_id[selected_match_id]
        home_team = str(fixture["home_team"])
        away_team = str(fixture["away_team"])
        match_name = f"{home_team} vs {away_team}"
        is_live_match = selected_date == now_utc.date()

        try:
            events = _load_whoscored_events(
                season, selected_match_id, live=is_live_match
            )
            shots = normalize_whoscored_shots(
                events,
                match_id=f"whoscored_{selected_match_id}",
                match_name=match_name,
                home_team=home_team,
                away_team=away_team,
            )
            live_shots = score_shots(shots)
        except (
            ConnectionError,
            OSError,
            ValueError,
            TypeError,
            KeyError,
            ImportError,
        ) as error:
            st.error(f"Could not load WhoScored events for this match: {error}")
            return

        if not events.empty and {"is_goal", "type", "team"}.issubset(events.columns):
            goals = events["is_goal"].fillna(False).astype(bool) | (
                events["type"].astype(str).str.casefold() == "goal"
            )
            goals_by_team = events.loc[goals, "team"].value_counts()
            home_score = int(goals_by_team.get(home_team, 0))
            away_score = int(goals_by_team.get(away_team, 0))
        else:
            home_score = _score_display(fixture.get("home_score"))
            away_score = _score_display(fixture.get("away_score"))
        st.subheader(f"{home_team} {home_score}–{away_score} {away_team}")
        if not events.empty and "expanded_minute" in events:
            latest_minute = pd.to_numeric(
                events["expanded_minute"], errors="coerce"
            ).max()
            if pd.notna(latest_minute):
                last_period = (
                    str(events["period"].dropna().iloc[-1])
                    if "period" in events and events["period"].notna().any()
                    else "Match"
                )
                st.caption(
                    f"Latest event: {last_period}, {int(latest_minute)}' · "
                    f"Refreshed {datetime.now().astimezone().strftime('%H:%M:%S')}"
                )
        else:
            st.caption(
                "No match events are available yet · "
                f"Refreshed {datetime.now().astimezone().strftime('%H:%M:%S')}"
            )
        if not is_live_match:
            st.caption("Viewing archived events for a past fixture.")
        st.info(
            "Model xG is scored by your StatsBomb-trained model. WhoScored does "
            "not supply every model input, so these live estimates are exploratory."
        )

        summary_columns = st.columns(2)
        for column, team in zip(summary_columns, (home_team, away_team)):
            team_shots = live_shots[live_shots["team"] == team]
            with column:
                st.metric(f"{team} shots", f"{len(team_shots)}")
                st.metric(f"{team} model xG", f"{team_shots['model_xg'].sum():.2f}")

        shots_tab, passes_tab, fouls_tab, touches_tab = st.tabs(
            ["Shots", "Player pass map", "Foul map", "Touch map"]
        )
        with shots_tab:
            if live_shots.empty:
                st.info("No shot events have been recorded for this match yet.")
            else:
                figure = _live_pitch_figure(
                    live_shots,
                    home_team=home_team,
                    away_team=away_team,
                )
                st.plotly_chart(
                    figure,
                    width="stretch",
                    key=f"live_pitch_{selected_match_id}",
                )
                shot_details = live_shots[
                    [
                        "period",
                        "timestamp",
                        "team",
                        "player_name",
                        "shot_outcome",
                        "model_xg",
                    ]
                ].rename(
                    columns={
                        "period": "Half",
                        "timestamp": "Time",
                        "team": "Team",
                        "player_name": "Player",
                        "shot_outcome": "Outcome",
                        "model_xg": "Model xG",
                    }
                )
                shot_details["_sort_half"] = pd.to_numeric(
                    shot_details["Half"], errors="coerce"
                )
                period_names = {
                    "firsthalf": 1,
                    "secondhalf": 2,
                    "extratime": 3,
                    "penaltyshootout": 4,
                }
                shot_details["_sort_half"] = shot_details["_sort_half"].fillna(
                    shot_details["Half"].astype(str).str.casefold().map(period_names)
                )
                shot_details["_sort_minute"] = pd.to_numeric(
                    shot_details["Time"].astype("string").str.extract(r"(\d+)")[0],
                    errors="coerce",
                )
                shot_details = shot_details.sort_values(
                    ["_sort_half", "_sort_minute"], na_position="last"
                ).drop(columns=["_sort_half", "_sort_minute"])
                st.dataframe(
                    shot_details,
                    hide_index=True,
                    width="stretch",
                )

        with passes_tab:
            passes = normalize_whoscored_passes(events)
            if passes.empty:
                st.info("No pass events are available for this match yet.")
            else:
                team_filter = st.selectbox(
                    "Team",
                    ["All teams", home_team, away_team],
                    key=f"pass_team_{selected_match_id}",
                )
                filtered_passes = passes
                if team_filter != "All teams":
                    filtered_passes = passes[passes["team"] == team_filter]
                filtered_passes = filtered_passes.copy()
                filtered_passes["player_display"] = filtered_passes[
                    "player"
                ].fillna("Unknown player").astype(str)
                players = sorted(filtered_passes["player_display"].unique())
                if not players:
                    st.info("No player passes are available for this team.")
                else:
                    selected_player = st.selectbox(
                        "Player",
                        players,
                        key=f"pass_player_{selected_match_id}",
                    )
                    player_passes = filtered_passes[
                        filtered_passes["player_display"] == selected_player
                    ]
                    outcomes = player_passes["outcome"].astype("string").str.casefold()
                    successful = outcomes.eq("successful").fillna(False)
                    known_outcomes = outcomes.isin(["successful", "unsuccessful"])
                    completed_count = int(successful.sum())
                    completion = (
                        f"{completed_count / int(known_outcomes.sum()):.0%}"
                        if known_outcomes.any()
                        else "—"
                    )
                    metric_columns = st.columns(2)
                    metric_columns[0].metric("Passes", len(player_passes))
                    metric_columns[1].metric("Completion", completion)
                    located_passes = player_passes.dropna(
                        subset=["x", "y", "end_x", "end_y"]
                    )
                    if located_passes.empty:
                        st.info(
                            "No pass events for this player have complete start and "
                            "end coordinates."
                        )
                    else:
                        st.plotly_chart(
                            _pass_map_figure(
                                player_passes,
                                away_team=away_team,
                            ),
                            width="stretch",
                            key=f"live_pass_map_{selected_match_id}",
                        )
                        st.caption(
                            "Arrows show pass direction; green is completed, red is "
                            "incomplete, and grey has no recorded outcome. Away-team "
                            "passes are mirrored so both teams attack left to right. "
                            "Completion rate excludes unknown outcomes."
                        )
                        if len(located_passes) < len(player_passes):
                            st.caption(
                                f"{len(player_passes) - len(located_passes)} pass "
                                "event(s) without complete coordinates are omitted."
                            )

        with touches_tab:
            touches = normalize_whoscored_touches(events)
            if touches.empty:
                st.info("No player events with locations are available for this match.")
            else:
                team_filter = st.selectbox(
                    "Team",
                    ["All teams", home_team, away_team],
                    key=f"touch_team_{selected_match_id}",
                )
                filtered_touches = touches
                if team_filter != "All teams":
                    filtered_touches = touches[touches["team"] == team_filter]
                players = sorted(filtered_touches["player"].astype(str).unique())
                if not players:
                    st.info("No located player events are available for this team.")
                else:
                    selected_player = st.selectbox(
                        "Player",
                        players,
                        key=f"touch_player_{selected_match_id}",
                    )
                    player_touches = filtered_touches[
                        filtered_touches["player"].astype(str) == selected_player
                    ]
                    st.metric("Located player actions", len(player_touches))
                    st.plotly_chart(
                        _touch_map_figure(player_touches, away_team=away_team),
                        width="stretch",
                        key=f"live_touch_map_{selected_match_id}",
                    )
                    st.caption(
                        "Points are location-tagged player events from WhoScored, "
                        "not tracking-derived records of every physical touch. "
                        "Away-team locations are mirrored so both teams attack "
                        "left to right."
                    )

        with fouls_tab:
            fouls = normalize_whoscored_fouls(events)
            if fouls.empty:
                st.info("No foul events are available for this match yet.")
            else:
                filter_columns = st.columns(2)
                selected_foul_team = filter_columns[0].selectbox(
                    "Team",
                    ["All teams", home_team, away_team],
                    key=f"foul_team_{selected_match_id}",
                )
                filtered_fouls = fouls.copy()
                if selected_foul_team != "All teams":
                    filtered_fouls = filtered_fouls[
                        filtered_fouls["team"] == selected_foul_team
                    ]
                filtered_fouls["player_display"] = filtered_fouls[
                    "player"
                ].fillna("Unknown player").astype(str)
                foul_players = sorted(filtered_fouls["player_display"].unique())
                selected_foul_player = filter_columns[1].selectbox(
                    "Player",
                    ["All players", *foul_players],
                    key=f"foul_player_{selected_match_id}",
                )
                if selected_foul_player != "All players":
                    filtered_fouls = filtered_fouls[
                        filtered_fouls["player_display"] == selected_foul_player
                    ]
                st.metric("Fouls committed", len(filtered_fouls))
                located_fouls = filtered_fouls.dropna(subset=["x", "y"])
                if located_fouls.empty:
                    st.info("No foul events in this selection have recorded locations.")
                else:
                    st.plotly_chart(
                        _foul_map_figure(
                            filtered_fouls,
                            home_team=home_team,
                            away_team=away_team,
                        ),
                        width="stretch",
                        key=f"live_foul_map_{selected_match_id}",
                    )
                    st.caption(
                        "Each marker is one foul committed. Hover to see the player "
                        "who committed it and the player fouled when identified in "
                        "the event feed. Away-team locations are mirrored."
                    )
                    if len(located_fouls) < len(filtered_fouls):
                        st.caption(
                            f"{len(filtered_fouls) - len(located_fouls)} foul "
                            "event(s) without coordinates are omitted."
                        )
                foul_details = filtered_fouls[
                    [
                        "timestamp",
                        "team",
                        "player_display",
                        "fouled_player",
                        "fouled_team",
                        "card_type",
                    ]
                ].rename(
                    columns={
                        "timestamp": "Time",
                        "team": "Committing team",
                        "player_display": "Foul committed by",
                        "fouled_player": "Player fouled",
                        "fouled_team": "Team fouled",
                        "card_type": "Card",
                    }
                )
                st.dataframe(foul_details, hide_index=True, width="stretch")

    render_live_matches()

with tab_shots:
    statsbomb_path = PROCESSED / "statsbomb_shots_scored.csv"
    metrica_path = PROCESSED / "metrica_shots_scored.csv"
    shot_sources = {}
    if statsbomb_path.exists():
        shot_sources["StatsBomb Open Data"] = (
            pd.read_csv(statsbomb_path),
            "x",
            "y",
            "statsbomb",
            120,
            80,
        )
    espn_path = PROCESSED / "espn_hull_forest_shots_scored.csv"
    if espn_path.exists():
        shot_sources["ESPN | Hull City 1-1 Nottingham Forest"] = (
            pd.read_csv(espn_path),
            "x",
            "y",
            "statsbomb",
            120,
            80,
        )
    if metrica_path.exists():
        shot_sources["Metrica samples"] = (
            pd.read_csv(metrica_path),
            "x_attacking",
            "y_attacking",
            "custom",
            105,
            68,
        )

    if shot_sources:
        selected_source = st.selectbox("Shot data", list(shot_sources))
        shots, x_column, y_column, pitch_type, pitch_length, pitch_width = (
            shot_sources[selected_source]
        )
        shots["match_id"] = shots["match_id"].astype(str)
        match_sides = {}
        if selected_source == "StatsBomb Open Data":
            matches_path = ROOT / "data" / "raw" / "statsbomb" / "matches.csv"
            match_names = {}
            if matches_path.exists():
                match_data = pd.read_csv(matches_path)
                for _, match in match_data.iterrows():
                    match_id = str(match["match_id"])
                    home_team = str(match["home_team"])
                    away_team = str(match["away_team"])
                    match_sides[match_id] = (home_team, away_team)
                    competition = _event_label(
                        match.get("competition_name"), "StatsBomb"
                    )
                    season = _event_label(match.get("season_name"), "")
                    competition_label = " ".join(
                        part for part in (competition, season) if part
                    )
                    match_names[match_id] = (
                        f"{competition_label} | {match['match_date']} | "
                        f"{match['home_team']} "
                        f"{int(match['home_score'])}-{int(match['away_score'])} "
                        f"{match['away_team']}"
                    )
            match_ids = sorted(
                shots["match_id"].unique(),
                key=lambda match_id: match_names.get(match_id, match_id),
            )
        else:
            if "match_name" in shots:
                match_names = (
                    shots[["match_id", "match_name"]]
                    .drop_duplicates("match_id")
                    .set_index("match_id")["match_name"]
                    .to_dict()
                )
            else:
                match_names = {
                    match_id: match_id.replace("_", " ")
                    for match_id in shots["match_id"].unique()
                }
            if {"home_team", "away_team"}.issubset(shots.columns):
                match_sides = {
                    str(row["match_id"]): (
                        str(row["home_team"]),
                        str(row["away_team"]),
                    )
                    for _, row in shots[
                        ["match_id", "home_team", "away_team"]
                    ].drop_duplicates("match_id").iterrows()
                }
            match_ids = sorted(shots["match_id"].unique())

        selected_match = st.selectbox(
            "Match",
            match_ids,
            format_func=lambda match_id: match_names.get(match_id, match_id),
        )
        match_shots = shots[shots["match_id"] == selected_match]
        teams = sorted(match_shots["team"].dropna().unique())
        if selected_source.startswith("ESPN |"):
            st.info(
                "Shot locations and outcomes are from ESPN match events. Model xG "
                "uses the StatsBomb-trained model; pressure and some shot-context "
                "features are unavailable, so treat these estimates as exploratory. "
                "Shot height is not supplied."
            )
        xso_totals = None
        if selected_source == "Metrica samples":
            xso_path = PROCESSED / "metrica_nonshot_opportunities_scored.csv"
            if xso_path.exists():
                xso_totals = pd.Series(dtype=float)
                opportunities = pd.read_csv(xso_path, low_memory=False)
                match_opportunities = opportunities[
                    opportunities["match_id"].astype(str) == selected_match
                ]
                if not match_opportunities.empty:
                    unique_opportunities = (
                        match_opportunities.sort_values(
                            "counterfactual_xg", ascending=False
                        )
                        .drop_duplicates(["match_id", "possession_id"])
                    )
                    xso_totals = unique_opportunities.groupby("team")[
                        "counterfactual_xg"
                    ].sum()

        st.subheader("Team totals")
        team_columns = st.columns(max(len(teams), 1))
        for column, team in zip(team_columns, teams):
            team_shots = match_shots[match_shots["team"] == team]
            team_xg = float(team_shots["model_xg"].sum())
            team_goals = int(
                pd.to_numeric(team_shots["goal"], errors="coerce").fillna(0).sum()
            )
            with column:
                st.markdown(f"#### {team}")
                xg_columns = st.columns(
                    2 if selected_source == "StatsBomb WC 2022" else 1
                )
                xg_columns[0].metric(
                    "Our model xG" if selected_source == "StatsBomb WC 2022" else "Model xG",
                    f"{team_xg:.2f}",
                    delta=f"{team_goals} goals",
                )
                if selected_source == "StatsBomb WC 2022":
                    native_xg = pd.to_numeric(
                        team_shots["statsbomb_xg"], errors="coerce"
                    ).sum(min_count=1)
                    xg_columns[1].metric(
                        "StatsBomb xG",
                        f"{native_xg:.2f}" if pd.notna(native_xg) else "N/A",
                        help="StatsBomb's supplied shot-level xG, shown as a reference.",
                    )
                if xso_totals is None:
                    st.metric(
                        "Model xSO",
                        "N/A",
                        help=(
                            "xSO requires full tracking. StatsBomb Open Data does "
                            "not include full-match player tracking."
                        ),
                    )
                else:
                    st.metric(
                        "Model xSO",
                        f"{float(xso_totals.get(team, 0.0)):.2f}",
                        help=(
                            "Sum of the highest counterfactual shot score in each "
                            "inferred possession. This is exploratory, not actual xG."
                        ),
                    )

        selected_teams = st.multiselect("Teams", teams, default=teams)
        filtered = match_shots[match_shots["team"].isin(selected_teams)].copy()
        filtered = filtered.dropna(subset=[x_column, y_column, "model_xg"])
        if selected_match in match_sides:
            _, left_team = match_sides.get(
                selected_match, (teams[0], teams[-1])
            )
        else:
            left_team = teams[-1] if len(teams) > 1 else None
        plot_x = filtered[x_column].tolist()
        if left_team is not None:
            plot_x = mirror_team_shot_x(
                plot_x,
                filtered["team"].tolist(),
                left_team=left_team,
                pitch_length=pitch_length,
            )
        chart_key = (
            f"shot_map_{selected_source}_{selected_match}_"
            f"{'_'.join(sorted(selected_teams))}"
        )
        st.subheader(f"{selected_source} shots")
        st.metric("Shots", f"{len(filtered):,}")
        if filtered.empty:
            st.info("No shots match the selected filters.")
        else:
            plot_data = filtered.reset_index(drop=True).copy()
            plot_data["plot_x"] = plot_x
            if {"shot_end_x", "shot_end_y"}.issubset(plot_data.columns):
                plot_data["plot_end_x"] = pd.to_numeric(
                    plot_data["shot_end_x"], errors="coerce"
                )
                plot_data["plot_end_y"] = pd.to_numeric(
                    plot_data["shot_end_y"], errors="coerce"
                )
                if left_team is not None:
                    plot_data["plot_end_x"] = plot_data["plot_end_x"].where(
                        plot_data["team"] != left_team,
                        pitch_length - plot_data["plot_end_x"],
                    )
            else:
                plot_data["plot_end_x"] = float("nan")
                plot_data["plot_end_y"] = float("nan")
            plot_data["is_goal"] = (
                pd.to_numeric(plot_data["goal"], errors="coerce")
                .fillna(0)
                .astype(bool)
            )
            plot_data["player_display"] = plot_data.apply(
                lambda shot: (
                    str(shot["player_name"])
                    if "player_name" in shot and pd.notna(shot["player_name"])
                    else str(shot.get("player_id", "Unknown"))
                ),
                axis=1,
            )
            plot_data["outcome_display"] = plot_data.apply(_shot_outcome_text, axis=1)
            plot_data["marker_class"] = plot_data["outcome_display"].map(
                shot_outcome_class
            )
            plot_data.loc[plot_data["is_goal"], "marker_class"] = "goal"
            plot_data["hover_text"] = plot_data.apply(
                lambda shot: (
                    f"<b>{shot['player_display']}</b><br>"
                    f"{shot['team']}<br>"
                    f"Model xG: {float(shot['model_xg']):.2f}<br>"
                    f"Outcome: {shot['outcome_display']}"
                    + (
                        f"<br>StatsBomb xG: {float(shot['statsbomb_xg']):.2f}"
                        if pd.notna(shot.get("statsbomb_xg"))
                        else ""
                    )
                ),
                axis=1,
            )

            team_colors = {
                team: TEAM_COLOR_OVERRIDES.get(
                    str(team).strip().casefold(),
                    TEAM_PALETTE[index % len(TEAM_PALETTE)],
                )
                for index, team in enumerate(teams)
            }
            figure = go.Figure()
            pitch_line = {"color": "#f8f9fa", "width": 2}
            figure.add_shape(
                type="rect",
                x0=0,
                y0=0,
                x1=pitch_length,
                y1=pitch_width,
                line=pitch_line,
                fillcolor="rgba(0,0,0,0)",
            )
            figure.add_shape(
                type="line",
                x0=pitch_length / 2,
                y0=0,
                x1=pitch_length / 2,
                y1=pitch_width,
                line=pitch_line,
            )
            centre_radius = pitch_width * 0.115
            figure.add_shape(
                type="circle",
                x0=pitch_length / 2 - centre_radius,
                y0=pitch_width / 2 - centre_radius,
                x1=pitch_length / 2 + centre_radius,
                y1=pitch_width / 2 + centre_radius,
                line=pitch_line,
            )
            box_depth = pitch_length * 0.15
            box_half_width = pitch_width * 0.275
            goal_area_depth = pitch_length * 0.05
            goal_area_half_width = pitch_width * 0.14
            for x0, x1 in (
                (0, box_depth),
                (pitch_length - box_depth, pitch_length),
            ):
                figure.add_shape(
                    type="rect",
                    x0=x0,
                    y0=pitch_width / 2 - box_half_width,
                    x1=x1,
                    y1=pitch_width / 2 + box_half_width,
                    line=pitch_line,
                    fillcolor="rgba(0,0,0,0)",
                )
            for x0, x1 in (
                (0, goal_area_depth),
                (pitch_length - goal_area_depth, pitch_length),
            ):
                figure.add_shape(
                    type="rect",
                    x0=x0,
                    y0=pitch_width / 2 - goal_area_half_width,
                    x1=x1,
                    y1=pitch_width / 2 + goal_area_half_width,
                    line=pitch_line,
                    fillcolor="rgba(0,0,0,0)",
                )

            goal_width = 8.0 if pitch_type == "statsbomb" else 7.32
            goal_depth = pitch_length * 0.02
            goal_y0 = pitch_width / 2 - goal_width / 2
            goal_y1 = pitch_width / 2 + goal_width / 2
            for x0, x1 in (
                (-goal_depth, 0),
                (pitch_length, pitch_length + goal_depth),
            ):
                figure.add_shape(
                    type="rect",
                    x0=x0,
                    y0=goal_y0,
                    x1=x1,
                    y1=goal_y1,
                    line=pitch_line,
                    fillcolor="rgba(255,255,255,0.05)",
                )
                for fraction in (0.25, 0.5, 0.75):
                    net_line = {"color": "rgba(248,249,250,0.45)", "width": 1}
                    figure.add_shape(
                        type="line",
                        x0=x0 + (x1 - x0) * fraction,
                        y0=goal_y0,
                        x1=x0 + (x1 - x0) * fraction,
                        y1=goal_y1,
                        line=net_line,
                    )
                    figure.add_shape(
                        type="line",
                        x0=x0,
                        y0=goal_y0 + (goal_y1 - goal_y0) * fraction,
                        x1=x1,
                        y1=goal_y0 + (goal_y1 - goal_y0) * fraction,
                        line=net_line,
                    )

            trace_rows: dict[int, list[int]] = {}
            row_coordinates = {
                row_index: (float(shot["plot_x"]), float(shot[y_column]))
                for row_index, shot in plot_data.iterrows()
            }
            marker_categories = (
                ("off_target", "Off target", "circle-open"),
                ("on_target", "On target", "circle"),
                ("blocked", "Blocked", "diamond"),
                ("other", "Other", "circle"),
            )
            colorbar_added = False
            for category, name, symbol in marker_categories:
                shot_rows = plot_data[plot_data["marker_class"] == category]
                if shot_rows.empty:
                    continue
                trace_index = len(figure.data)
                marker = {
                    "symbol": symbol,
                    "size": 19 if category == "off_target" else 16,
                    "color": shot_rows["team"].map(team_colors).tolist(),
                }
                if category == "off_target":
                    marker["line"] = {
                        "color": shot_rows["team"].map(team_colors).tolist(),
                        "width": 3,
                    }
                else:
                    marker["line"] = {"color": "#132a20", "width": 1}
                figure.add_trace(
                    go.Scatter(
                        x=shot_rows["plot_x"],
                        y=shot_rows[y_column],
                        mode="markers",
                        marker=marker,
                        customdata=shot_rows.index.tolist(),
                        text=shot_rows["hover_text"],
                        hovertemplate="%{text}<extra></extra>",
                        name=name,
                        showlegend=False,
                    )
                )
                trace_rows[trace_index] = shot_rows.index.tolist()

            goal_rows = plot_data[plot_data["marker_class"] == "goal"]
            if not goal_rows.empty:
                trace_index = len(figure.data)
                figure.add_trace(
                    go.Scatter(
                        x=goal_rows["plot_x"],
                        y=goal_rows[y_column],
                        mode="markers+text",
                        text=["⚽"] * len(goal_rows),
                        textfont={"size": 16},
                        marker={
                            "symbol": "circle",
                            "size": 23,
                            "color": goal_rows["team"].map(team_colors).tolist(),
                            "line": {"color": "#132a20", "width": 1},
                        },
                        customdata=goal_rows.index.tolist(),
                        hovertext=goal_rows["hover_text"],
                        hovertemplate="%{hovertext}<extra></extra>",
                        name="Goal",
                        showlegend=False,
                    )
                )
                trace_rows[trace_index] = goal_rows.index.tolist()

            hovered_row = selected_row_from_plot_events(
                _event_points(st.session_state.get(chart_key)),
                trace_rows,
                row_coordinates,
            )
            if hovered_row is not None:
                shot = plot_data.iloc[hovered_row]
                if pd.notna(shot["plot_end_x"]) and pd.notna(shot["plot_end_y"]):
                    start_x = float(shot["plot_x"])
                    start_y = float(shot[y_column])
                    end_x = min(
                        max(float(shot["plot_end_x"]), -goal_depth),
                        pitch_length + goal_depth,
                    )
                    end_y = min(max(float(shot["plot_end_y"]), 0.0), pitch_width)
                    if (start_x, start_y) != (end_x, end_y):
                        figure.add_annotation(
                            x=end_x,
                            y=end_y,
                            ax=start_x,
                            ay=start_y,
                            xref="x",
                            yref="y",
                            axref="x",
                            ayref="y",
                            text="",
                            showarrow=True,
                            arrowhead=2,
                            arrowsize=1,
                            arrowwidth=2,
                            arrowcolor="#ff4b4b",
                        )

            for team, color in team_colors.items():
                figure.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        marker={
                            "size": 12,
                            "color": color,
                            "line": {"color": "#132a20", "width": 1},
                        },
                        name=team,
                        hoverinfo="skip",
                    )
                )
            legend_markers = (
                ("Off target", "circle-open"),
                ("On target", "circle"),
                ("Blocked", "diamond"),
            )
            for name, symbol in legend_markers:
                figure.add_trace(
                    go.Scatter(
                        x=[None],
                        y=[None],
                        mode="markers",
                        marker={
                            "symbol": symbol,
                            "size": 12,
                            "color": "#ffffff",
                            "line": {"color": "#132a20", "width": 1},
                        },
                        name=name,
                        hoverinfo="skip",
                    )
                )
            figure.add_trace(
                go.Scatter(
                    x=[None],
                    y=[None],
                    mode="text",
                    text=["⚽"],
                    textfont={"size": 18},
                    name="Goal",
                    hoverinfo="skip",
                )
            )
            figure.update_layout(
                title=f"Shot locations | {match_names.get(selected_match, selected_match)}",
                height=560,
                margin={"l": 12, "r": 12, "t": 55, "b": 12},
                plot_bgcolor="#173b2b",
                paper_bgcolor="#173b2b",
                font={"color": "white"},
                legend={
                    "orientation": "h",
                    "y": 1.08,
                    "x": 0,
                    "font": {"color": "#ffffff"},
                },
                xaxis={
                    "range": [-goal_depth, pitch_length + goal_depth],
                    "visible": False,
                    "constrain": "domain",
                },
                yaxis={
                    "range": [pitch_width, 0],
                    "visible": False,
                    "scaleanchor": "x",
                    "scaleratio": 1,
                    "constrain": "domain",
                },
                hoverlabel={"bgcolor": "#ffffff", "font": {"color": "#111111"}},
            )
            hover_points = _event_points(
                plotly_events(
                    _PlotlyEventsFigure(figure),
                    click_event=True,
                    hover_event=True,
                    override_height=560,
                    override_width="100%",
                    key=chart_key,
                )
            )
            selected_row = selected_row_from_plot_events(
                hover_points, trace_rows, row_coordinates
            )

            st.subheader("Selected shot")
            if selected_row is None:
                st.caption("Hover over or click a shot marker to see its details.")
            else:
                shot = plot_data.iloc[selected_row]
                st.markdown(f"#### {shot['player_display']} — {shot['team']}")
                detail_columns = st.columns(3)
                detail_columns[0].metric(
                    (
                        "Our model xG"
                        if selected_source == "StatsBomb WC 2022"
                        else "Model xG"
                    ),
                    f"{float(shot['model_xg']):.2f}",
                )
                detail_columns[1].metric("Outcome", shot["outcome_display"])
                if pd.notna(shot.get("statsbomb_xg")):
                    detail_columns[2].metric(
                        "StatsBomb xG",
                        f"{float(shot['statsbomb_xg']):.2f}",
                    )
                body_part = shot.get("body_part")
                shot_type = shot.get("shot_type")
                if pd.isna(body_part):
                    is_header = shot.get("header", False)
                    body_part = (
                        "Header"
                        if pd.notna(is_header) and bool(is_header)
                        else "Other"
                    )
                if pd.isna(shot_type):
                    shot_type = "Open play"
                st.caption(f"{body_part} · {shot_type}")
                st.subheader("Shot destination relative to goal")
                st.plotly_chart(
                    _goal_mouth_figure(
                        shot,
                        team_color=team_colors[shot["team"]],
                        pitch_width=pitch_width,
                        pitch_type=pitch_type,
                        mirror_lateral=shot["team"] == left_team,
                    ),
                    width="stretch",
                )
                if (
                    shot.get("marker_class") != "blocked"
                    and pd.isna(shot.get("shot_end_z"))
                ):
                    st.caption(
                        "Height was not recorded for this shot; the marker is "
                        "shown at ground level."
                    )
                elif shot.get("marker_class") == "blocked":
                    st.caption(
                        "The pitch arrow shows where the shot was blocked; it "
                        "does not have a goal-mouth destination."
                    )
            st.caption(
                "Marker color identifies the team. Hollow circles are off target, "
                "filled circles are on target, diamonds are blocked, and ⚽ marks "
                "goals. Hover over a shot to trace its recorded path to the endpoint; "
                "hovering or clicking also shows its xG, outcome, and goal-mouth "
                "endpoint. The away team's horizontal coordinates are mirrored."
            )
        st.dataframe(
            filtered.sort_values("model_xg", ascending=False),
            width="stretch",
        )
    else:
        st.info("Run scripts/run_pipeline.py to create the shot model outputs.")

with tab_opportunities:
    st.subheader("Metrica non-shot counterfactual xG")
    opportunities_path = PROCESSED / "metrica_nonshot_opportunities_scored.csv"
    rankings_path = RANKINGS / "metrica_counterfactual_opportunities.csv"
    if opportunities_path.exists() and rankings_path.exists():
        opportunities = pd.read_csv(opportunities_path)
        rankings = pd.read_csv(rankings_path)
        players = sorted(rankings["player_id"].dropna().unique())
        selected_players = st.multiselect("Players", players, default=players)
        filtered = opportunities[opportunities["player_id"].isin(selected_players)]
        st.dataframe(
            rankings[rankings["player_id"].isin(selected_players)],
            width="stretch",
        )
        st.dataframe(
            filtered.sort_values("counterfactual_xg", ascending=False),
            width="stretch",
        )
        image = SHOT_MAPS / "metrica_nonshot_opportunities.png"
        if image.exists():
            st.image(str(image), caption="Metrica non-shot opportunity map")
        st.warning(
            "These are counterfactual model estimates, not observed goals or "
            "proof that a player should have shot. The Metrica sample is small."
        )
    else:
        st.info("Non-shot scores are not available yet.")

with tab_validation:
    st.subheader("Match-held-out validation")
    summary_path = REPORTS / "validation_summary.csv"
    calibration_path = REPORTS / "calibration.png"
    if summary_path.exists():
        st.dataframe(pd.read_csv(summary_path), width="stretch")
    else:
        st.info("Validation summary is not available yet.")
    if calibration_path.exists():
        st.image(str(calibration_path), caption="Calibration by source and model")
