"""Score shot and non-shot situations, then create opportunity rankings/maps."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from mplsoccer import Pitch

from pipeline_utils import (
    METRICA_FEATURES,
    MODELS,
    PLAYER_RANKINGS,
    PROCESSED,
    SHOT_MAPS,
    STATSBOMB_CATEGORICAL_FEATURES,
    STATSBOMB_NUMERIC_FEATURES,
    ensure_directories,
    load_settings,
)


def _score(
    data: pd.DataFrame,
    artifact_path: Path,
    feature_columns: list[str],
    score_name: str,
) -> pd.DataFrame:
    if not artifact_path.exists():
        raise FileNotFoundError(f"Trained model is missing: {artifact_path}")
    artifact: dict[str, Any] = joblib.load(artifact_path)
    if artifact["validation"].startswith("not_available"):
        print(
            f"Warning: {artifact_path.name} has no match-held-out validation; "
            "scores are exploratory.",
            file=sys.stderr,
        )
    missing = [column for column in feature_columns if column not in data]
    if missing:
        raise ValueError(f"Scoring data is missing features: {missing}")
    scored = data.copy()
    scored[score_name] = artifact["model"].predict_proba(
        scored[feature_columns]
    )[:, 1]
    return scored


def _save_statsbomb_shot_map(shots: pd.DataFrame) -> None:
    pitch = Pitch(pitch_type="statsbomb", line_color="white", pitch_color="#173b2b")
    figure, axis = pitch.draw(figsize=(12, 8))
    pitch.scatter(
        shots["x"],
        shots["y"],
        ax=axis,
        c=shots["model_xg"],
        cmap="magma",
        s=22,
        edgecolors="black",
        linewidths=0.25,
    )
    figure.savefig(SHOT_MAPS / "statsbomb_shot_xg.png", dpi=160, bbox_inches="tight")
    plt.close(figure)


def _save_metrica_opportunity_map(opportunities: pd.DataFrame) -> None:
    pitch = Pitch(
        pitch_type="custom",
        pitch_length=105,
        pitch_width=68,
        line_color="white",
        pitch_color="#173b2b",
    )
    figure, axis = pitch.draw(figsize=(12, 8))
    if not opportunities.empty:
        pitch.scatter(
            opportunities["x_attacking"],
            opportunities["y_attacking"],
            ax=axis,
            c=opportunities["counterfactual_xg"],
            cmap="magma",
            s=30,
            edgecolors="black",
            linewidths=0.25,
        )
    figure.savefig(
        SHOT_MAPS / "metrica_nonshot_opportunities.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close(figure)


def main() -> None:
    ensure_directories()
    settings = load_settings()
    try:
        statsbomb_model = settings["modeling"]["selected_statsbomb_model"]
        statsbomb_path = MODELS / f"statsbomb_{statsbomb_model}_final.joblib"
        statsbomb = pd.read_csv(PROCESSED / "statsbomb_shots.csv")
        statsbomb = _score(
            statsbomb,
            statsbomb_path,
            STATSBOMB_NUMERIC_FEATURES + STATSBOMB_CATEGORICAL_FEATURES,
            "model_xg",
        )
        statsbomb.to_csv(PROCESSED / "statsbomb_shots_scored.csv", index=False)
        _save_statsbomb_shot_map(statsbomb)

        metrica_model = settings["modeling"]["selected_metrica_model"]
        metrica_path = MODELS / f"metrica_{metrica_model}_final.joblib"
        metrica_shots = pd.read_csv(PROCESSED / "metrica_shots.csv")
        metrica_shots = _score(
            metrica_shots, metrica_path, METRICA_FEATURES, "model_xg"
        )
        metrica_shots.to_csv(PROCESSED / "metrica_shots_scored.csv", index=False)

        nonshot_path = PROCESSED / "metrica_nonshot_opportunities.csv"
        nonshots = pd.read_csv(nonshot_path, low_memory=False)
        nonshots = _score(
            nonshots, metrica_path, METRICA_FEATURES, "counterfactual_xg"
        )
        nonshots.to_csv(
            PROCESSED / "metrica_nonshot_opportunities_scored.csv", index=False
        )
        _save_metrica_opportunity_map(nonshots)

        if nonshots.empty:
            rankings = pd.DataFrame(
                columns=[
                    "player_id",
                    "team",
                    "opportunity_count",
                    "total_counterfactual_xg",
                    "mean_counterfactual_xg",
                ]
            )
        else:
            unique_opportunities = (
                nonshots.sort_values("counterfactual_xg", ascending=False)
                .drop_duplicates(["match_id", "possession_id"])
            )
            rankings = (
                unique_opportunities.groupby(["player_id", "team"], as_index=False)
                .agg(
                    opportunity_count=("possession_id", "count"),
                    total_counterfactual_xg=("counterfactual_xg", "sum"),
                    mean_counterfactual_xg=("counterfactual_xg", "mean"),
                )
                .sort_values(
                    "total_counterfactual_xg", ascending=False, ignore_index=True
                )
            )
            minimum = settings["modeling"]["minimum_player_opportunities"]
            rankings = rankings[rankings["opportunity_count"] >= minimum]
        rankings.to_csv(
            PLAYER_RANKINGS / "metrica_counterfactual_opportunities.csv",
            index=False,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"Scoring and ranking failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    print(
        f"Scored {len(statsbomb):,} StatsBomb shots, "
        f"{len(metrica_shots):,} Metrica shots, and "
        f"{len(nonshots):,} Metrica non-shot observations."
    )
    print(f"Rankings written to {PLAYER_RANKINGS}")


if __name__ == "__main__":
    main()
