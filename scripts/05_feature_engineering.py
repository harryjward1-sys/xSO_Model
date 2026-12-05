"""Join Metrica events to tracking frames and create model-ready features."""

from __future__ import annotations

import sys

import pandas as pd

from metrica import engineer_game_features, load_tracking_game, read_events
from pipeline_utils import (
    INTERMEDIATE,
    PROCESSED,
    RAW,
    ensure_directories,
    load_settings,
)


def main() -> None:
    ensure_directories()
    settings = load_settings()
    max_frame_distance = settings["metrica"]["max_frame_distance_seconds"]
    game_ids = settings["metrica"]["games"]
    shot_candidate_path = INTERMEDIATE / "metrica_shot_candidates.csv"
    nonshot_candidate_path = INTERMEDIATE / "metrica_nonshot_candidates.csv"
    if not shot_candidate_path.exists() or not nonshot_candidate_path.exists():
        print(
            "Run 03_create_shot_dataset.py and 04_create_nonshot_dataset.py first.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    shot_candidates = pd.read_csv(shot_candidate_path, low_memory=False)
    nonshot_candidates = pd.read_csv(nonshot_candidate_path, low_memory=False)
    shot_frames = []
    nonshot_frames = []
    try:
        for game_id in game_ids:
            game_dir = RAW / "tracking" / game_id
            epts_path = game_dir / f"{game_id}_events.json"
            if epts_path.exists():
                metadata_path = game_dir / f"{game_id}_metadata.xml"
                events = read_events(epts_path, game_id, metadata_path)
            else:
                events_path = game_dir / f"{game_id}_RawEventsData.csv"
                events = read_events(events_path, game_id)
            tracking, players = load_tracking_game(game_dir, game_id)
            game_shot_ids = set(
                shot_candidates.loc[
                    shot_candidates["match_id"] == game_id, "event_id"
                ].astype(str)
            )
            game_nonshots = nonshot_candidates[
                nonshot_candidates["possession_id"]
                .astype(str)
                .str.startswith(f"{game_id}_")
            ]
            shots, nonshots = engineer_game_features(
                events,
                tracking,
                players,
                match_id=game_id,
                max_frame_distance_seconds=max_frame_distance,
                shot_event_ids=game_shot_ids,
                nonshot_candidates=game_nonshots.to_dict(orient="records"),
            )
            if not shots.empty:
                shot_frames.append(shots)
            if not nonshots.empty:
                nonshot_frames.append(nonshots)
    except (OSError, ValueError, KeyError) as error:
        print(f"Metrica feature engineering failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error

    if not shot_frames:
        print(
            "No Metrica shots could be matched to tracking frames.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    shots = pd.concat(shot_frames, ignore_index=True)
    shots.to_csv(PROCESSED / "metrica_shots.csv", index=False)
    nonshots = (
        pd.concat(nonshot_frames, ignore_index=True)
        if nonshot_frames
        else pd.DataFrame()
    )
    nonshots.to_csv(PROCESSED / "metrica_nonshot_opportunities.csv", index=False)
    print(
        f"Created {len(shots):,} tracking-enriched Metrica shots and "
        f"{len(nonshots):,} non-shot observations."
    )


if __name__ == "__main__":
    main()
