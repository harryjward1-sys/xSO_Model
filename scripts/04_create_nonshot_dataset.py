"""Identify controlled receptions and carries as non-shot candidate moments."""

from __future__ import annotations

import sys

import pandas as pd

from metrica import _nonshot_candidates
from pipeline_utils import INTERMEDIATE, ensure_directories


def main() -> None:
    ensure_directories()
    source = INTERMEDIATE / "metrica_events.csv"
    if not source.exists():
        print("Run 02_extract_events.py before creating non-shot data.", file=sys.stderr)
        raise SystemExit(1)
    events = pd.read_csv(source, low_memory=False)
    candidates = pd.DataFrame(_nonshot_candidates(events))
    if candidates.empty:
        print(
            "No controlled Metrica receptions, recoveries, or carries were found.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    candidates["actual_shot"] = 0
    candidates.to_csv(INTERMEDIATE / "metrica_nonshot_candidates.csv", index=False)
    print(f"Created {len(candidates):,} Metrica non-shot candidate moments.")


if __name__ == "__main__":
    main()
