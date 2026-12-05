"""Download StatsBomb Open Data and the public Metrica sample matches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from statsbombpy import sb

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "config" / "settings.json"
METRICA_BASE = (
    "https://raw.githubusercontent.com/metrica-sports/sample-data/master/data"
)
METRICA_FILES = (
    "{game}/{game}_RawEventsData.csv",
    "{game}/{game}_RawTrackingData_Home_Team.csv",
    "{game}/{game}_RawTrackingData_Away_Team.csv",
)
METRICA_EPTS_FILES = (
    "{game}/{game}_events.json",
    "{game}/{game}_metadata.xml",
    "{game}/{game}_tracking.txt",
)


def load_settings() -> dict[str, Any]:
    with SETTINGS_PATH.open(encoding="utf-8") as settings_file:
        return json.load(settings_file)


def download_statsbomb(
    selections: list[dict[str, int]],
    limit_matches: int | None = None,
) -> None:
    target = ROOT / "data" / "raw" / "statsbomb"
    events_dir = target / "events"
    events_dir.mkdir(parents=True, exist_ok=True)

    competitions = sb.competitions(fmt="dataframe")
    selection_records = []
    match_frames = []
    download_batches = []
    selections_path = target / "selections.json"
    if selections_path.exists():
        with selections_path.open(encoding="utf-8") as selection_file:
            selection_records.extend(json.load(selection_file))

    for selection in selections:
        competition_id = selection["competition_id"]
        season_id = selection["season_id"]
        selected = competitions[
            (competitions["competition_id"] == competition_id)
            & (competitions["season_id"] == season_id)
        ]
        if selected.empty:
            raise ValueError(
                f"StatsBomb competition {competition_id}, season {season_id} "
                "was not found in the Open Data catalog."
            )

        metadata = selected.iloc[0].to_dict()
        selection_records = [
            record
            for record in selection_records
            if (
                int(record["competition_id"]),
                int(record["season_id"]),
            )
            != (competition_id, season_id)
        ]
        selection_records.append(metadata)

        matches = sb.matches(competition_id, season_id, fmt="dataframe").copy()
        matches["competition_id"] = competition_id
        matches["season_id"] = season_id
        matches["competition_name"] = metadata.get("competition_name")
        matches["season_name"] = metadata.get("season_name")
        match_frames.append(matches)
        download_batches.append(matches)

    matches_path = target / "matches.csv"
    if matches_path.exists():
        match_frames.insert(0, pd.read_csv(matches_path, low_memory=False))
    combined_matches = pd.concat(match_frames, ignore_index=True, sort=False)
    combined_matches = combined_matches.drop_duplicates("match_id", keep="last")
    combined_matches.to_csv(matches_path, index=False)
    selection_records.sort(
        key=lambda record: (
            int(record["competition_id"]),
            int(record["season_id"]),
        )
    )
    with selections_path.open("w", encoding="utf-8") as selection_file:
        json.dump(
            selection_records,
            selection_file,
            ensure_ascii=False,
            default=str,
            indent=2,
        )

    for matches in download_batches:
        if limit_matches is not None:
            matches = matches.head(limit_matches)
        for match_id in matches["match_id"].astype(int):
            destination = events_dir / f"{match_id}.json"
            if destination.exists():
                print(f"Already downloaded StatsBomb match {match_id}")
                continue
            event_map = sb.events(match_id=match_id, fmt="json")
            events = list(event_map.values())
            temporary = destination.with_suffix(".json.tmp")
            with temporary.open("w", encoding="utf-8") as output_file:
                json.dump(events, output_file, ensure_ascii=False)
            temporary.replace(destination)
            print(f"Downloaded StatsBomb match {match_id} ({len(events)} events)")


def download_metrica(games: list[str], refresh: bool = False) -> None:
    target = ROOT / "data" / "raw" / "tracking"
    target.mkdir(parents=True, exist_ok=True)
    for game in games:
        game_dir = target / game
        game_dir.mkdir(parents=True, exist_ok=True)
        templates = METRICA_EPTS_FILES if game == "Sample_Game_3" else METRICA_FILES
        for template in templates:
            filename = template.format(game=game)
            destination = game_dir / Path(filename).name
            if destination.exists() and not refresh:
                print(f"Already downloaded {destination.name}")
                continue
            url = f"{METRICA_BASE}/{filename}"
            response = requests.get(url, stream=True, timeout=(15, 120))
            response.raise_for_status()
            temporary = destination.with_suffix(destination.suffix + ".tmp")
            try:
                with temporary.open("wb") as output_file:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            output_file.write(chunk)
                temporary.replace(destination)
            finally:
                if temporary.exists():
                    temporary.unlink()
            print(f"Downloaded {url}")


def main() -> None:
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        choices=("all", "statsbomb", "metrica"),
        default="all",
        help="Which public source to download (default: all).",
    )
    parser.add_argument("--competition-id", type=int)
    parser.add_argument("--season-id", type=int)
    parser.add_argument(
        "--limit-matches",
        type=int,
        help="Optional small-run limit for StatsBomb events.",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Re-download Metrica files even if they already exist.",
    )
    args = parser.parse_args()

    statsbomb = settings["statsbomb"]
    if args.limit_matches is not None and args.limit_matches < 1:
        parser.error("--limit-matches must be a positive integer.")
    if (args.competition_id is None) != (args.season_id is None):
        parser.error("--competition-id and --season-id must be supplied together.")
    selections = statsbomb.get(
        "selections",
        [
            {
                "competition_id": statsbomb["competition_id"],
                "season_id": statsbomb["season_id"],
            }
        ],
    )
    if args.competition_id is not None:
        selections = [
            {
                "competition_id": args.competition_id,
                "season_id": args.season_id,
            }
        ]
    if any(
        selection["competition_id"] < 1 or selection["season_id"] < 1
        for selection in selections
    ):
        parser.error("Competition and season IDs must be positive integers.")

    try:
        if args.source in ("all", "statsbomb"):
            download_statsbomb(selections, limit_matches=args.limit_matches)
        if args.source in ("all", "metrica"):
            download_metrica(settings["metrica"]["games"], refresh=args.refresh)
    except (OSError, requests.RequestException, ValueError, KeyError) as error:
        print(f"Data download failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
