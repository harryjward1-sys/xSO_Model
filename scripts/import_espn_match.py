"""Import and score the ESPN shot events for Hull City vs Nottingham Forest."""

from __future__ import annotations

import json
import sys

if __package__:
    from .espn_feed import fetch_match_summary, parse_match_summary, score_shots
    from .pipeline_utils import PROCESSED
else:
    from espn_feed import fetch_match_summary, parse_match_summary, score_shots
    from pipeline_utils import PROCESSED

EVENT_ID = "401879220"
MATCH_ID = f"espn_{EVENT_ID}"
MATCH_NAME = "2026-12-02 | Hull City 1-1 Nottingham Forest"
OUTPUT_PATH = PROCESSED / "espn_hull_forest_shots_scored.csv"


def main() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    shots = parse_match_summary(
        fetch_match_summary(EVENT_ID),
        match_id=MATCH_ID,
        match_name=MATCH_NAME,
        expected_teams=("Hull City", "Nottingham Forest"),
    )
    scored = score_shots(shots)
    scored.to_csv(OUTPUT_PATH, index=False)
    print(
        f"Imported {len(scored)} ESPN shots for Hull City vs Nottingham Forest "
        f"to {OUTPUT_PATH}."
    )


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        print(f"ESPN match import failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
