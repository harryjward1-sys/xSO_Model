import importlib
import json
import sys
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from metrica import (
    _nonshot_candidates,
    infer_attack_directions,
    load_tracking_game,
    read_events,
    tracking_features,
    _orient,
)
from pipeline_utils import (
    mirror_team_shot_x,
    point_to_segment_distance,
    selected_row_from_plot_events,
    shot_outcome_class,
    shot_geometry,
)
from import_espn_match import parse_match_summary
from espn_feed import live_matches_from_scoreboard
from soccerdata_live import (
    available_fixture_dates,
    fixtures_for_date,
    normalize_whoscored_fouls,
    normalize_whoscored_passes,
    normalize_whoscored_shots,
    normalize_whoscored_touches,
)


class StatsBombShotDatasetTests(unittest.TestCase):
    def test_event_extraction_attaches_competition_and_season_metadata(self):
        module = importlib.import_module("02_extract_events")
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            raw = root / "raw"
            events_dir = raw / "statsbomb" / "events"
            intermediate = root / "intermediate"
            events_dir.mkdir(parents=True)
            intermediate.mkdir()
            (events_dir / "123.json").write_text(
                json.dumps([{"id": 1, "type": {"name": "Shot"}}]),
                encoding="utf-8",
            )
            pd.DataFrame(
                [
                    {
                        "match_id": 123,
                        "competition_id": 2,
                        "season_id": 27,
                        "competition_name": "Premier League",
                        "season_name": "2015/2016",
                        "match_date": "2016-05-01",
                    }
                ]
            ).to_csv(raw / "statsbomb" / "matches.csv", index=False)
            with (
                patch.object(module, "RAW", raw),
                patch.object(module, "INTERMEDIATE", intermediate),
            ):
                extracted = module.extract_statsbomb()

            event = json.loads(
                (intermediate / "statsbomb_events.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )

        self.assertEqual(extracted, 1)
        self.assertEqual(event["competition_id"], 2)
        self.assertEqual(event["season_id"], 27)
        self.assertEqual(event["competition_name"], "Premier League")
        self.assertEqual(event["season_name"], "2015/2016")
        self.assertEqual(event["match_date"], "2016-05-01")

    def test_penalty_shots_are_included_with_goal_and_native_xg(self):
        module = importlib.import_module("03_create_shot_dataset")
        event = {
            "match_id": 123,
            "competition_id": 43,
            "competition_name": "FIFA World Cup",
            "season_id": 106,
            "season_name": "2022",
            "match_date": "2022-12-01",
            "period": 1,
            "location": [108.1, 40.1],
            "player": {"id": 1, "name": "Shooter"},
            "team": {"name": "Ecuador"},
            "shot": {
                "type": {"name": "Penalty"},
                "outcome": {"name": "Goal"},
                "statsbomb_xg": 0.7835,
                "end_location": [120.0, 42.0, 1.2],
            },
        }
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            intermediate = root / "intermediate"
            processed = root / "processed"
            intermediate.mkdir()
            processed.mkdir()
            (intermediate / "statsbomb_events.jsonl").write_text(
                json.dumps(event) + "\n", encoding="utf-8"
            )
            with (
                patch.object(module, "INTERMEDIATE", intermediate),
                patch.object(module, "PROCESSED", processed),
            ):
                shots = module.create_statsbomb_shots()

        self.assertEqual(len(shots), 1)
        self.assertEqual(shots.loc[0, "shot_type"], "Penalty")
        self.assertEqual(shots.loc[0, "shot_outcome"], "Goal")
        self.assertEqual(shots.loc[0, "goal"], 1)
        self.assertEqual(shots.loc[0, "competition_name"], "FIFA World Cup")
        self.assertEqual(shots.loc[0, "season_name"], "2022")
        self.assertEqual(shots.loc[0, "match_date"], "2022-12-01")
        self.assertAlmostEqual(shots.loc[0, "statsbomb_xg"], 0.7835)
        self.assertAlmostEqual(shots.loc[0, "shot_end_x"], 120.0)
        self.assertAlmostEqual(shots.loc[0, "shot_end_y"], 42.0)
        self.assertAlmostEqual(shots.loc[0, "shot_end_z"], 1.2)


class StatsBombDownloadTests(unittest.TestCase):
    def test_multiple_selections_merge_and_preserve_existing_match_metadata(self):
        module = importlib.import_module("01_download_data")
        competitions = pd.DataFrame(
            [
                {
                    "competition_id": 2,
                    "season_id": 27,
                    "competition_name": "Premier League",
                    "season_name": "2015/2016",
                },
                {
                    "competition_id": 11,
                    "season_id": 27,
                    "competition_name": "La Liga",
                    "season_name": "2015/2016",
                },
            ]
        )
        matches_by_selection = [
            pd.DataFrame([{"match_id": 101, "home_team": "A", "away_team": "B"}]),
            pd.DataFrame([{"match_id": 201, "home_team": "C", "away_team": "D"}]),
        ]
        with tempfile.TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            target = root / "data" / "raw" / "statsbomb"
            target.mkdir(parents=True)
            pd.DataFrame([{"match_id": 99, "home_team": "Existing"}]).to_csv(
                target / "matches.csv", index=False
            )
            (target / "selections.json").write_text(
                json.dumps(
                    [
                        {
                            "competition_id": 43,
                            "season_id": 106,
                            "competition_name": "FIFA World Cup",
                        }
                    ]
                ),
                encoding="utf-8",
            )
            with (
                patch.object(module, "ROOT", root),
                patch.object(module.sb, "competitions", return_value=competitions),
                patch.object(
                    module.sb, "matches", side_effect=matches_by_selection
                ),
                patch.object(
                    module.sb,
                    "events",
                    side_effect=lambda match_id, fmt: {
                        "event": {"id": f"event-{match_id}"}
                    },
                ),
            ):
                module.download_statsbomb(
                    [
                        {"competition_id": 2, "season_id": 27},
                        {"competition_id": 11, "season_id": 27},
                    ]
                )

            saved_matches = pd.read_csv(target / "matches.csv")
            self.assertEqual(set(saved_matches["match_id"]), {99, 101, 201})
            saved_selections = json.loads(
                (target / "selections.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                {
                    (item["competition_id"], item["season_id"])
                    for item in saved_selections
                },
                {(43, 106), (2, 27), (11, 27)},
            )
            self.assertTrue((target / "events" / "101.json").exists())
            self.assertTrue((target / "events" / "201.json").exists())


class StatsBombSeasonHoldoutTests(unittest.TestCase):
    def test_each_competition_season_is_held_out_as_a_disjoint_group(self):
        module = importlib.import_module("06_train_model")
        data = pd.DataFrame(
            {
                "competition_id": [2, 2, 11, 11, 43, 43],
                "season_id": [27, 27, 27, 27, 106, 106],
            }
        )

        splits = module._season_holdouts(data)

        self.assertEqual(len(splits), 3)
        for selection, train_indices, test_indices in splits:
            train_groups = set(
                zip(
                    data.iloc[train_indices]["competition_id"],
                    data.iloc[train_indices]["season_id"],
                )
            )
            test_groups = set(
                zip(
                    data.iloc[test_indices]["competition_id"],
                    data.iloc[test_indices]["season_id"],
                )
            )
            self.assertEqual(len(test_groups), 1)
            self.assertNotIn(next(iter(test_groups)), train_groups)
            self.assertIn("/", selection)

    def test_missing_competition_season_metadata_disables_season_holdout(self):
        module = importlib.import_module("06_train_model")
        data = pd.DataFrame(
            {"competition_id": [2, None], "season_id": [27, None]}
        )

        self.assertEqual(module._season_holdouts(data), [])


class EspnMatchImportTests(unittest.TestCase):
    def test_shot_events_are_scaled_and_checked_against_team_totals(self):
        summary = {
            "boxscore": {
                "teams": [
                    {
                        "team": {"displayName": "Hull City"},
                        "homeAway": "home",
                        "statistics": [{"name": "totalShots", "displayValue": "1"}],
                    },
                    {
                        "team": {"displayName": "Nottingham Forest"},
                        "homeAway": "away",
                        "statistics": [{"name": "totalShots", "displayValue": "1"}],
                    },
                ]
            },
            "commentary": [
                {
                    "time": {"displayValue": "4'"},
                    "play": {
                        "id": "hull-shot",
                        "type": {"type": "shot-off-target", "text": "Shot Off Target"},
                        "team": {"displayName": "Hull City"},
                        "participants": [
                            {"athlete": {"displayName": "Hull Shooter"}}
                        ],
                        "period": {"number": 1},
                        "fieldPositionX": 95.5,
                        "fieldPositionY": 42.5,
                        "fieldPosition2X": 100.0,
                        "fieldPosition2Y": 40.5,
                        "goalPositionY": 40.5,
                    },
                },
                {
                    "time": {"displayValue": "43'"},
                    "play": {
                        "id": "forest-goal",
                        "type": {"type": "goal", "text": "Goal"},
                        "team": {"displayName": "Nottingham Forest"},
                        "participants": [
                            {"athlete": {"displayName": "Forest Scorer"}}
                        ],
                        "period": {"number": 1},
                        "fieldPositionX": 79.6,
                        "fieldPositionY": 38.7,
                        "fieldPosition2X": 100.0,
                        "fieldPosition2Y": 51.3,
                        "goalPositionY": 51.3,
                    },
                },
            ],
        }

        shots = parse_match_summary(summary)

        self.assertEqual(len(shots), 2)
        self.assertAlmostEqual(shots.loc[0, "x"], 114.6)
        self.assertAlmostEqual(shots.loc[0, "y"], 34.0)
        self.assertAlmostEqual(shots.loc[0, "shot_end_x"], 120.0)
        self.assertAlmostEqual(shots.loc[0, "goal_position_y"], 32.4)
        self.assertEqual(shots["goal"].sum(), 1)
        self.assertEqual(shots.loc[1, "home_team"], "Hull City")
        self.assertEqual(shots.loc[1, "away_team"], "Nottingham Forest")

    def test_live_summary_accepts_partial_shot_totals_and_other_teams(self):
        summary = {
            "boxscore": {
                "teams": [
                    {
                        "team": {"displayName": "Tottenham Hotspur"},
                        "homeAway": "home",
                        "statistics": [{"name": "totalShots", "displayValue": "2"}],
                    },
                    {
                        "team": {"displayName": "Fulham"},
                        "homeAway": "away",
                        "statistics": [{"name": "totalShots", "displayValue": "0"}],
                    },
                ]
            },
            "commentary": [
                {
                    "time": {"displayValue": "12'"},
                    "play": {
                        "id": "live-shot",
                        "type": {"type": "shot-off-target", "text": "Shot Off Target"},
                        "team": {"displayName": "Tottenham Hotspur"},
                        "participants": [
                            {"athlete": {"displayName": "Live Shooter"}}
                        ],
                        "period": {"number": 1},
                        "fieldPositionX": 90.0,
                        "fieldPositionY": 40.0,
                        "fieldPosition2X": 100.0,
                        "fieldPosition2Y": 40.0,
                    },
                }
            ],
        }

        shots = parse_match_summary(
            summary,
            match_id="espn_live_1",
            match_name="Fulham at Tottenham Hotspur",
            validate_totals=False,
        )

        self.assertEqual(len(shots), 1)
        self.assertEqual(shots.loc[0, "match_id"], "espn_live_1")
        self.assertEqual(shots.loc[0, "team"], "Tottenham Hotspur")

    def test_live_match_discovery_includes_halftime_but_not_scheduled_games(self):
        scoreboard = {
            "events": [
                {
                    "id": "live-id",
                    "name": "Fulham at Tottenham Hotspur",
                    "competitions": [
                        {
                            "status": {
                                "displayClock": "HT",
                                "type": {"state": "in", "detail": "HT"},
                            },
                            "competitors": [
                                {
                                    "homeAway": "home",
                                    "team": {"displayName": "Tottenham Hotspur"},
                                    "score": "0",
                                },
                                {
                                    "homeAway": "away",
                                    "team": {"displayName": "Fulham"},
                                    "score": "1",
                                },
                            ],
                        }
                    ],
                },
                {
                    "id": "scheduled-id",
                    "competitions": [
                        {"status": {"type": {"state": "pre"}}, "competitors": []}
                    ],
                },
            ]
        }

        matches = live_matches_from_scoreboard(scoreboard)

        self.assertEqual(len(matches), 1)
        self.assertEqual(matches[0]["event_id"], "live-id")
        self.assertEqual(matches[0]["status"], "HT")
        self.assertEqual(matches[0]["home_score"], "0")
        self.assertEqual(matches[0]["away_score"], "1")


class SoccerDataLiveTests(unittest.TestCase):
    def test_whoscored_touches_keep_located_player_actions_and_scale_coordinates(self):
        events = pd.DataFrame(
            [
                {
                    "event_id": 1,
                    "type": "Pass",
                    "period": "FirstHalf",
                    "expanded_minute": 4,
                    "second": 12,
                    "team": "Home",
                    "player": "Player One",
                    "x": 25,
                    "y": 75,
                },
                {
                    "event_id": 2,
                    "type": "Start",
                    "team": "Home",
                    "player": "Player One",
                    "x": 10,
                    "y": 10,
                },
                {
                    "event_id": 3,
                    "type": "Tackle",
                    "team": "Home",
                    "player": "Player Two",
                    "x": None,
                    "y": 20,
                },
                {
                    "event_id": 4,
                    "type": "Interception",
                    "team": "Home",
                    "player": None,
                    "x": 30,
                    "y": 40,
                },
            ]
        )

        touches = normalize_whoscored_touches(events)

        self.assertEqual(len(touches), 1)
        self.assertEqual(touches.loc[0, "event_type"], "Pass")
        self.assertEqual(touches.loc[0, "timestamp"], "4' 12s")
        self.assertAlmostEqual(touches.loc[0, "x"], 30.0)
        self.assertAlmostEqual(touches.loc[0, "y"], 60.0)

    def test_whoscored_passes_are_scaled_and_keep_outcomes_and_missing_endpoints(self):
        events = pd.DataFrame(
            [
                {
                    "event_id": 1,
                    "type": "Pass",
                    "period": "FirstHalf",
                    "expanded_minute": 1,
                    "second": 5,
                    "team": "Home",
                    "player": "Passer",
                    "outcome_type": "Successful",
                    "x": 10,
                    "y": 20,
                    "end_x": 30,
                    "end_y": 40,
                },
                {
                    "event_id": 2,
                    "type": "Pass",
                    "period": "FirstHalf",
                    "expanded_minute": 2,
                    "second": 0,
                    "team": "Home",
                    "player": "Passer",
                    "outcome_type": "Unsuccessful",
                    "x": 20,
                    "y": 30,
                    "end_x": None,
                    "end_y": None,
                },
                {"event_id": 3, "type": "Foul"},
            ]
        )

        passes = normalize_whoscored_passes(events)

        self.assertEqual(len(passes), 2)
        self.assertEqual(passes.loc[0, "timestamp"], "1' 05s")
        self.assertEqual(passes.loc[0, "outcome"], "Successful")
        self.assertAlmostEqual(passes.loc[0, "x"], 12.0)
        self.assertAlmostEqual(passes.loc[0, "y"], 16.0)
        self.assertAlmostEqual(passes.loc[0, "end_x"], 36.0)
        self.assertAlmostEqual(passes.loc[0, "end_y"], 32.0)
        self.assertTrue(pd.isna(passes.loc[1, "end_x"]))

    def test_whoscored_fouls_are_filtered_and_scaled(self):
        events = pd.DataFrame(
            [
                {
                    "event_id": 1,
                    "type": "Foul",
                    "period": "FirstHalf",
                    "expanded_minute": 12,
                    "second": 30,
                    "team": "Fulham",
                    "player": "Player fouled",
                    "outcome_type": "Successful",
                    "x": 25,
                    "y": 75,
                },
                {
                    "event_id": 2,
                    "type": "Foul",
                    "period": "FirstHalf",
                    "expanded_minute": 12,
                    "second": 30,
                    "team": "Tottenham",
                    "player": "Fouler",
                    "outcome_type": "Unsuccessful",
                    "card_type": "Yellow",
                    "x": 24,
                    "y": 76,
                },
                {"event_id": 3, "type": "Pass", "x": 10, "y": 20},
                {
                    "event_id": 4,
                    "type": "Foul",
                    "period": "FirstHalf",
                    "expanded_minute": 25,
                    "second": 4,
                    "team": "Away",
                    "player": "Unpaired fouler",
                    "outcome_type": "Unsuccessful",
                    "x": None,
                    "y": None,
                },
            ]
        )
        events.index = pd.MultiIndex.from_tuples(
            [("ENG-Premier League", 2026, "Match")] * len(events)
        )

        fouls = normalize_whoscored_fouls(events)

        self.assertEqual(len(fouls), 2)
        committed = fouls.iloc[0]
        self.assertEqual(committed["event_id"], "2")
        self.assertEqual(committed["timestamp"], "12' 30s")
        self.assertEqual(committed["team"], "Tottenham")
        self.assertEqual(committed["player"], "Fouler")
        self.assertEqual(committed["fouled_team"], "Fulham")
        self.assertEqual(committed["fouled_player"], "Player fouled")
        self.assertEqual(fouls.loc[0, "card_type"], "Yellow")
        self.assertAlmostEqual(committed["x"], 28.8)
        self.assertAlmostEqual(committed["y"], 60.8)
        self.assertTrue(pd.isna(fouls.loc[1, "x"]))
        self.assertTrue(pd.isna(fouls.loc[1, "fouled_player"]))

    def test_whoscored_shots_are_scaled_and_normalized_for_model(self):
        events = pd.DataFrame(
            [
                {
                    "event_id": 1,
                    "player_id": 10,
                    "player": "Shooter",
                    "team": "Tottenham",
                    "period": "FirstHalf",
                    "minute": 12,
                    "second": 30,
                    "expanded_minute": 12,
                    "type": "SavedShot",
                    "is_shot": True,
                    "is_goal": False,
                    "x": 50.0,
                    "y": 40.0,
                    "end_x": 90.0,
                    "end_y": 50.0,
                    "goal_mouth_y": 50.0,
                    "blocked_x": None,
                    "blocked_y": None,
                    "qualifiers": [
                        {"type": {"displayName": "RightFoot"}},
                        {"type": {"displayName": "FirstTouch"}},
                    ],
                },
                {
                    "event_id": 2,
                    "player_id": 20,
                    "player": "Scorer",
                    "team": "Fulham",
                    "period": "FirstHalf",
                    "minute": 44,
                    "second": 0,
                    "expanded_minute": 44,
                    "type": "Goal",
                    "is_shot": True,
                    "is_goal": True,
                    "x": 75.0,
                    "y": 50.0,
                    "end_x": None,
                    "end_y": None,
                    "goal_mouth_y": 50.0,
                    "blocked_x": None,
                    "blocked_y": None,
                    "qualifiers": [{"type": {"displayName": "Head"}}],
                },
            ]
        )

        shots = normalize_whoscored_shots(
            events,
            match_id="whoscored_1",
            match_name="Tottenham vs Fulham",
            home_team="Tottenham",
            away_team="Fulham",
        )

        self.assertEqual(len(shots), 2)
        self.assertAlmostEqual(shots.loc[0, "x"], 60.0)
        self.assertAlmostEqual(shots.loc[0, "y"], 32.0)
        self.assertEqual(shots.loc[0, "body_part"], "Foot")
        self.assertEqual(shots.loc[0, "first_time"], 1.0)
        self.assertEqual(shots.loc[0, "shot_outcome"], "Saved")
        self.assertEqual(shots.loc[1, "goal"], 1)
        self.assertEqual(shots.loc[1, "shot_outcome"], "Goal")

    def test_schedule_filter_uses_fixture_date_and_timezone(self):
        schedule = pd.DataFrame(
            {
                "game_id": [1, 2],
                "date": [
                    "2026-12-03T20:00:00Z",
                    "2026-12-04T00:15:00Z",
                ],
            },
            index=pd.MultiIndex.from_tuples(
                [
                    ("ENG-Premier League", 2026, "Tottenham-Fulham"),
                    ("ENG-Premier League", 2026, "Other-Match"),
                ],
                names=["league", "season", "game"],
            ),
        )

        fixtures = fixtures_for_date(schedule, date(2026, 12, 3))

        self.assertEqual(fixtures["game_id"].tolist(), [1])

    def test_available_fixture_dates_are_unique_sorted_and_ignore_invalid_dates(self):
        schedule = pd.DataFrame(
            {
                "game_id": [1, 2, 3, 4],
                "date": [
                    "2026-12-03T20:00:00Z",
                    "2026-12-03T21:00:00Z",
                    "2026-12-04T00:15:00Z",
                    "not-a-date",
                ],
            }
        )

        dates = available_fixture_dates(schedule)

        self.assertEqual(dates, [date(2026, 12, 3), date(2026, 12, 4)])

class GeometryTests(unittest.TestCase):
    def test_plot_hover_selects_nearest_point_when_events_overlap(self):
        selected = selected_row_from_plot_events(
            [
                {"curveNumber": 0, "pointNumber": 0, "x": 10.0, "y": 20.0},
                {"curveNumber": 1, "pointNumber": 0, "x": 10.2, "y": 20.2},
            ],
            {0: [7], 1: [2]},
            {7: (10.0, 20.0), 2: (14.0, 24.0)},
        )
        self.assertEqual(selected, 7)

    def test_plot_hover_coordinates_correct_a_mismatched_trace_index(self):
        selected = selected_row_from_plot_events(
            [
                {
                    "curveNumber": 0,
                    "pointNumber": 0,
                    "x": 10.680000000000007,
                    "y": 38,
                },
                {
                    "curveNumber": 1,
                    "pointNumber": 0,
                    "x": 13.319999999999993,
                    "y": 43.2,
                },
            ],
            {0: [7], 1: [2]},
            {2: (13.32, 43.2), 7: (10.68, 38.0)},
        )
        self.assertEqual(selected, 7)

    def test_shot_endpoint_uses_attack_oriented_pitch_coordinates(self):
        self.assertEqual(_orient(1.0, 0.5, attack_right=False), (0.0, 34.0))

    def test_shot_outcomes_map_to_distinct_marker_classes(self):
        self.assertEqual(shot_outcome_class("Off T"), "off_target")
        self.assertEqual(shot_outcome_class("HEAD-WOODWORK-OUT"), "off_target")
        self.assertEqual(shot_outcome_class("ON TARGET-SAVED"), "on_target")
        self.assertEqual(shot_outcome_class("Blocked"), "blocked")
        self.assertEqual(shot_outcome_class("ON TARGET|GOAL"), "goal")

    def test_shot_map_mirrors_only_the_team_assigned_to_the_left_end(self):
        normalized_x = mirror_team_shot_x(
            [100.0, 100.0],
            ["Home", "Away"],
            left_team="Away",
            pitch_length=120.0,
        )
        self.assertEqual(normalized_x, [100.0, 20.0])

    def test_shot_geometry_near_goal_centre_has_expected_distance_and_angle(self):
        distance, angle = shot_geometry(
            104.0, 34.0, goal_x=105.0, goal_y=34.0, goal_width=7.32
        )
        self.assertAlmostEqual(distance, 1.0)
        self.assertGreater(angle, 2.0)

    def test_point_to_segment_distance_uses_segment_not_infinite_line(self):
        self.assertAlmostEqual(
            point_to_segment_distance(2.0, 1.0, 0.0, 0.0, 1.0, 0.0),
            2**0.5,
        )

    def test_attack_direction_uses_shot_location_and_opponent_symmetry(self):
        events = pd.DataFrame(
            [
                {"Team": "Home", "Period": 1, "Type": "SHOT", "Start X": 0.8},
                {"Team": "Away", "Period": 1, "Type": "PASS", "Start X": 0.2},
            ]
        )
        directions = infer_attack_directions(events)
        self.assertTrue(directions[("Home", 1)])
        self.assertFalse(directions[("Away", 1)])

    def test_tracking_features_calculate_defensive_pressure_and_open_goal(self):
        row = pd.Series(
            {
                "Home_Player1_x": 0.8,
                "Home_Player1_y": 0.5,
                "Away_Player2_x": 0.805,
                "Away_Player2_y": 0.5,
                "Away_Player3_x": 0.65,
                "Away_Player3_y": 0.2,
            }
        )
        features = tracking_features(
            row,
            None,
            team="Home",
            player_id="Player1",
            attack_right=True,
            players={"Home": ["Player1"], "Away": ["Player2", "Player3"]},
            delta_seconds=None,
        )
        self.assertGreater(features["nearest_defender_distance"], 0)
        self.assertEqual(features["defenders_within_2m"], 1.0)
        self.assertGreaterEqual(features["open_goal_width"], 0.0)
        self.assertLessEqual(features["open_goal_width"], 7.32)

    def test_nonshot_candidates_use_receiver_and_pass_end_time(self):
        events = pd.DataFrame(
            [
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 2.0,
                    "End Time [s]": 2.5,
                    "From": "Player1",
                    "To": "Player2",
                    "End X": 0.95,
                    "End Y": 0.5,
                    "Start X": 0.2,
                    "Start Y": 0.5,
                    "match_id": "game",
                    "event_id": "10",
                }
            ]
        )
        candidates = _nonshot_candidates(events)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["player_id"], "Player2")
        self.assertEqual(candidates[0]["timestamp"], 2.5)

    def test_nonshot_candidates_exclude_receipts_far_from_goal(self):
        events = pd.DataFrame(
            [
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 2.0,
                    "End Time [s]": 2.5,
                    "From": "Player1",
                    "To": "Player2",
                    "Start X": 0.2,
                    "Start Y": 0.5,
                    "End X": 0.5,
                    "End Y": 0.5,
                    "match_id": "game",
                    "event_id": "10",
                }
            ]
        )
        self.assertEqual(_nonshot_candidates(events), [])

    def test_candidate_directions_are_inferred_per_match(self):
        events = pd.DataFrame(
            [
                {
                    "Type": "SHOT",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 1.0,
                    "Start X": 0.8,
                    "Start Y": 0.5,
                    "match_id": "right",
                    "event_id": "r-shot",
                },
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 2.0,
                    "End Time [s]": 2.5,
                    "From": "Player1",
                    "To": "Player2",
                    "Start X": 0.7,
                    "Start Y": 0.5,
                    "End X": 0.95,
                    "End Y": 0.5,
                    "match_id": "right",
                    "event_id": "r-pass",
                },
                {
                    "Type": "SHOT",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 1.0,
                    "Start X": 0.2,
                    "Start Y": 0.5,
                    "match_id": "left",
                    "event_id": "l-shot",
                },
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 2.0,
                    "End Time [s]": 2.5,
                    "From": "Player1",
                    "To": "Player2",
                    "Start X": 0.3,
                    "Start Y": 0.5,
                    "End X": 0.05,
                    "End Y": 0.5,
                    "match_id": "left",
                    "event_id": "l-pass",
                },
            ]
        )
        candidates = _nonshot_candidates(events)
        self.assertEqual(
            {candidate["event_id"] for candidate in candidates},
            {"r-pass", "l-pass"},
        )

    def test_multiple_receipts_in_one_team_sequence_share_possession_id(self):
        events = pd.DataFrame(
            [
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 1.0,
                    "End Time [s]": 1.5,
                    "From": "Player1",
                    "To": "Player2",
                    "Start X": 0.8,
                    "Start Y": 0.5,
                    "End X": 0.95,
                    "End Y": 0.5,
                    "match_id": "game",
                    "event_id": "first",
                },
                {
                    "Type": "PASS",
                    "Team": "Home",
                    "Period": 1,
                    "Start Time [s]": 2.0,
                    "End Time [s]": 2.5,
                    "From": "Player2",
                    "To": "Player3",
                    "Start X": 0.95,
                    "Start Y": 0.5,
                    "End X": 0.96,
                    "End Y": 0.5,
                    "match_id": "game",
                    "event_id": "second",
                },
            ]
        )
        candidates = _nonshot_candidates(events)
        self.assertEqual(len(candidates), 2)
        self.assertEqual(candidates[0]["possession_id"], candidates[1]["possession_id"])

    def test_epts_events_and_tracking_use_metadata_player_and_period_mapping(self):
        metadata_xml = """<?xml version="1.0"?>
<main>
  <Metadata>
    <GlobalConfig>
      <FrameRate>25</FrameRate>
      <ProviderGlobalParameters>
        <ProviderParameter><Name>first_half_start</Name><Value>1</Value></ProviderParameter>
        <ProviderParameter><Name>first_half_end</Name><Value>25</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_start</Name><Value>26</Value></ProviderParameter>
        <ProviderParameter><Name>second_half_end</Name><Value>50</Value></ProviderParameter>
      </ProviderGlobalParameters>
    </GlobalConfig>
    <Sessions><Session><MatchParameters><Score idLocalTeam="A" idVisitingTeam="B"/></MatchParameters></Session></Sessions>
    <Teams>
      <Team id="A"><Name>Team A</Name><ProviderTeamsParameters><ProviderParameter><Name>attack_direction_first_half</Name><Value>left_to_right</Value></ProviderParameter></ProviderTeamsParameters></Team>
      <Team id="B"><Name>Team B</Name><ProviderTeamsParameters><ProviderParameter><Name>attack_direction_first_half</Name><Value>right_to_left</Value></ProviderParameter></ProviderTeamsParameters></Team>
    </Teams>
    <Players>
      <Player id="P1" teamId="A"><Name>A Player</Name></Player>
      <Player id="P2" teamId="B"><Name>B Player</Name></Player>
    </Players>
    <PlayerChannels>
      <PlayerChannel id="p1x" playerId="P1" channelId="x"/>
      <PlayerChannel id="p1y" playerId="P1" channelId="y"/>
      <PlayerChannel id="p2x" playerId="P2" channelId="x"/>
      <PlayerChannel id="p2y" playerId="P2" channelId="y"/>
    </PlayerChannels>
  </Metadata>
  <DataFormatSpecifications>
    <DataFormatSpecification startFrame="1" endFrame="25" separator=":">
      <StringRegister name="frameCount"/>
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p1x"/><PlayerChannelRef playerChannelId="p1y"/></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p2x"/><PlayerChannelRef playerChannelId="p2y"/></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x"/><BallChannelRef channelId="y"/></SplitRegister>
    </DataFormatSpecification>
    <DataFormatSpecification startFrame="26" endFrame="50" separator=":">
      <StringRegister name="frameCount"/>
      <SplitRegister separator=";">
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p1x"/><PlayerChannelRef playerChannelId="p1y"/></SplitRegister>
        <SplitRegister separator=","><PlayerChannelRef playerChannelId="p2x"/><PlayerChannelRef playerChannelId="p2y"/></SplitRegister>
      </SplitRegister>
      <SplitRegister separator=","><BallChannelRef channelId="x"/><BallChannelRef channelId="y"/></SplitRegister>
    </DataFormatSpecification>
  </DataFormatSpecifications>
</main>
"""
        with tempfile.TemporaryDirectory() as temporary_dir:
            game_dir = Path(temporary_dir)
            metadata_path = game_dir / "Test_Game_metadata.xml"
            metadata_path.write_text(metadata_xml, encoding="utf-8")
            tracking_path = game_dir / "Test_Game_tracking.txt"
            tracking_path.write_text(
                "1:0.1,0.2;0.8,0.4:NaN,NaN\n"
                "26:0.3,0.4;0.7,0.6:NaN,NaN\n",
                encoding="ascii",
            )
            events_path = game_dir / "Test_Game_events.json"
            events_path.write_text(
                json.dumps(
                    {
                        "data": [
                            {
                                "index": 1,
                                "team": {"id": "A", "name": "Team A"},
                                "type": {"name": "SHOT"},
                                "subtypes": [{"name": "GOAL"}],
                                "start": {
                                    "frame": 26,
                                    "time": 1.04,
                                    "x": 0.8,
                                    "y": 0.5,
                                },
                                "end": {"frame": 26, "time": 1.04},
                                "period": 2,
                                "from": {"id": "P1", "name": "A Player"},
                                "to": None,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            events = read_events(events_path, "Test_Game", metadata_path)
            tracking, players = load_tracking_game(game_dir, "Test_Game")

        self.assertEqual(events.loc[0, "Type"], "SHOT")
        self.assertEqual(events.loc[0, "Subtype"], "GOAL")
        self.assertEqual(events.loc[0, "Team"], "Team A")
        self.assertEqual(events.loc[0, "Start Time [s]"], 0.0)
        self.assertFalse(infer_attack_directions(events)[("Team A", 2)])
        self.assertEqual(players["Team A"], ["A Player"])
        self.assertEqual(players["Team B"], ["B Player"])
        second_half = tracking[tracking["period"] == 2].iloc[0]
        self.assertEqual(second_half["time"], 0.0)
        self.assertEqual(second_half["Team A_A Player_x"], 0.3)


if __name__ == "__main__":
    unittest.main()
