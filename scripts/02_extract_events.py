"""Normalize downloaded event files into intermediate, source-specific datasets."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from metrica import read_events
from pipeline_utils import INTERMEDIATE, RAW, ensure_directories, load_settings


def extract_statsbomb() -> int:
    event_files = sorted((RAW / "statsbomb" / "events").glob("*.json"))
    if not event_files:
        raise FileNotFoundError(
            "No StatsBomb event files found. Run 01_download_data.py first."
        )
    match_metadata = {}
    matches_path = RAW / "statsbomb" / "matches.csv"
    if matches_path.exists():
        matches = pd.read_csv(matches_path, low_memory=False)
        if {"match_id", "competition_id", "season_id"}.issubset(matches.columns):
            for _, match in matches.iterrows():
                match_id = str(int(match["match_id"]))
                match_metadata[match_id] = {
                    column: match.get(column)
                    for column in (
                        "competition_id",
                        "season_id",
                        "competition_name",
                        "season_name",
                        "match_date",
                    )
                }

    destination = INTERMEDIATE / "statsbomb_events.jsonl"
    count = 0
    with destination.open("w", encoding="utf-8") as output_file:
        for event_file in event_files:
            with event_file.open(encoding="utf-8") as source_file:
                events = json.load(source_file)
            for event in events:
                raw_match_id = event.get("match_id")
                match_id = (
                    int(event_file.stem)
                    if raw_match_id is None or pd.isna(raw_match_id)
                    else int(raw_match_id)
                )
                event["match_id"] = match_id
                for column, value in match_metadata.get(str(match_id), {}).items():
                    if pd.notna(value):
                        if column in {"competition_id", "season_id"}:
                            value = int(value)
                        else:
                            value = str(value)
                        event.setdefault(column, value)
                output_file.write(json.dumps(event, ensure_ascii=False) + "\n")
                count += 1
    return count


def extract_metrica() -> int:
    frames = []
    for game_id in load_settings()["metrica"]["games"]:
        game_dir = RAW / "tracking" / game_id
        epts_path = game_dir / f"{game_id}_events.json"
        if epts_path.exists():
            metadata_path = game_dir / f"{game_id}_metadata.xml"
            frames.append(read_events(epts_path, game_id, metadata_path))
            continue
        events_path = game_dir / f"{game_id}_RawEventsData.csv"
        if not events_path.exists():
            raise FileNotFoundError(
                f"No Metrica event data found for {game_id}. "
                "Run 01_download_data.py first."
            )
        frames.append(read_events(events_path, game_id))

    pd.concat(frames, ignore_index=True).to_csv(
        INTERMEDIATE / "metrica_events.csv", index=False
    )
    return sum(len(frame) for frame in frames)


def main() -> None:
    ensure_directories()
    try:
        statsbomb_count = extract_statsbomb()
        metrica_count = extract_metrica()
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"Event extraction failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"Extracted {statsbomb_count:,} StatsBomb events and "
        f"{metrica_count:,} Metrica events."
    )


if __name__ == "__main__":
    main()
