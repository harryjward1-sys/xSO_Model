"""Train logistic-regression and XGBoost shot-success models per source."""

from __future__ import annotations

import argparse
import json
import re
import sys
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from pipeline_utils import (
    METRICA_FEATURES,
    MODELS,
    PLAYER_RANKINGS,
    PROCESSED,
    REPORTS,
    STATSBOMB_CATEGORICAL_FEATURES,
    STATSBOMB_NUMERIC_FEATURES,
    ensure_directories,
    load_settings,
)


def _preprocessor(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    transformers: list[tuple[str, Any, list[str]]] = [
        ("numeric", numeric_pipeline, numeric)
    ]
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore", sparse_output=True),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    return ColumnTransformer(transformers, remainder="drop")


def _holdout(
    groups: pd.Series,
    target: pd.Series,
    test_fraction: float,
    random_seed: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    if groups.nunique() < 3:
        return None
    splitter = GroupShuffleSplit(
        n_splits=80,
        test_size=test_fraction,
        random_state=random_seed,
    )
    indices = np.arange(len(groups))
    for train_index, test_index in splitter.split(indices, target, groups):
        if target.iloc[train_index].nunique() == 2 and target.iloc[test_index].nunique() == 2:
            return train_index, test_index
    return None


def _season_holdouts(
    data: pd.DataFrame,
) -> list[tuple[str, np.ndarray, np.ndarray]]:
    required = {"competition_id", "season_id"}
    if not required.issubset(data.columns):
        return []
    selection_data = data[["competition_id", "season_id"]]
    if selection_data.isna().any().any():
        return []

    selections = (
        selection_data.astype(str)
        .agg(" / ".join, axis=1)
        .reset_index(drop=True)
    )
    indices = np.arange(len(data))
    splits = []
    for selection in sorted(selections.unique()):
        test_mask = selections.eq(selection).to_numpy()
        train_index = indices[~test_mask]
        test_index = indices[test_mask]
        if len(train_index) and len(test_index):
            splits.append((selection, train_index, test_index))
    return splits


def _metrics(y_true: pd.Series, probabilities: np.ndarray) -> dict[str, float | None]:
    result: dict[str, float | None] = {
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "roc_auc": None,
    }
    if y_true.nunique() == 2:
        result["roc_auc"] = float(roc_auc_score(y_true, probabilities))
    return result


def _model_pipeline(
    numeric: list[str],
    categorical: list[str],
    kind: str,
    random_seed: int,
) -> Pipeline:
    if kind == "logistic_regression":
        estimator = LogisticRegression(max_iter=1500, random_state=random_seed)
    elif kind == "xgboost":
        estimator = XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            n_estimators=300,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=random_seed,
            n_jobs=4,
        )
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    return Pipeline(
        [
            ("preprocessor", _preprocessor(numeric, categorical)),
            ("classifier", estimator),
        ]
    )


def _train_dataset(
    name: str,
    data_path: Path,
    numeric: list[str],
    categorical: list[str],
    settings: dict[str, Any],
) -> list[dict[str, Any]]:
    if not data_path.exists():
        raise FileNotFoundError(f"Required training data is missing: {data_path}")
    data = pd.read_csv(data_path, low_memory=False)
    if "goal" not in data:
        raise ValueError(f"{data_path.name} has no 'goal' target column.")
    data = data.dropna(subset=["goal", "match_id"]).copy()
    data["goal"] = pd.to_numeric(data["goal"], errors="coerce")
    data = data.dropna(subset=["goal"])
    data["goal"] = data["goal"].astype(int)
    if data["goal"].nunique() != 2:
        raise ValueError(f"{name} data must contain both goals and non-goals.")
    missing_features = [column for column in numeric + categorical if column not in data]
    if missing_features:
        raise ValueError(f"{name} dataset is missing features: {missing_features}")

    x = data[numeric + categorical]
    y = data["goal"]
    groups = data["match_id"].astype(str)
    split = _holdout(
        groups,
        y,
        settings["modeling"]["test_fraction"],
        settings["modeling"]["random_seed"],
    )
    results = []
    for kind in ("logistic_regression", "xgboost"):
        evaluation: dict[str, Any] = {
            "dataset": name,
            "model": kind,
            "rows": int(len(data)),
            "unique_matches": int(groups.nunique()),
            "goals": int(y.sum()),
            "validation": "match_holdout",
            "metrics": None,
        }
        season_holdout_predictions = []
        season_holdout_metrics = []
        for selection, train_index, test_index in _season_holdouts(data):
            y_train = y.iloc[train_index]
            if y_train.nunique() != 2:
                continue
            evaluator = _model_pipeline(
                numeric, categorical, kind, settings["modeling"]["random_seed"]
            )
            evaluator.fit(x.iloc[train_index], y_train)
            probabilities = evaluator.predict_proba(x.iloc[test_index])[:, 1]
            y_test = y.iloc[test_index]
            prediction_columns = [
                column
                for column in (
                    "competition_id",
                    "competition_name",
                    "season_id",
                    "season_name",
                    "match_date",
                    "match_id",
                    "event_id",
                    "player_id",
                    "body_part",
                    "distance_units",
                    "goal",
                    "statsbomb_xg",
                )
                if column in data
            ]
            predictions = data.iloc[test_index][prediction_columns].copy()
            predictions["validation_selection"] = selection
            predictions["y_true"] = y_test.to_numpy()
            predictions["y_probability"] = probabilities
            season_holdout_predictions.append(predictions)
            season_holdout_metrics.append(
                {
                    "heldout_selection": selection,
                    "test_rows": int(len(test_index)),
                    "test_matches": int(groups.iloc[test_index].nunique()),
                    "metrics": _metrics(y_test, probabilities),
                }
            )
        if season_holdout_predictions:
            pd.concat(season_holdout_predictions, ignore_index=True).to_csv(
                REPORTS / f"{name}_{kind}_season_holdout_predictions.csv",
                index=False,
            )
            evaluation["season_holdout_metrics"] = season_holdout_metrics
        elif "competition_id" in data and "season_id" in data:
            evaluation["season_holdout_metrics"] = (
                "not_available: no valid competition-season holdouts"
            )

        if split is not None:
            train_index, test_index = split
            evaluator = _model_pipeline(
                numeric, categorical, kind, settings["modeling"]["random_seed"]
            )
            evaluator.fit(x.iloc[train_index], y.iloc[train_index])
            probabilities = evaluator.predict_proba(x.iloc[test_index])[:, 1]
            y_test = y.iloc[test_index]
            evaluation["metrics"] = _metrics(y_test, probabilities)
            evaluation["test_rows"] = int(len(test_index))
            evaluation["test_matches"] = int(groups.iloc[test_index].nunique())
            prediction_columns = [
                column
                for column in (
                    "match_id",
                    "event_id",
                    "player_id",
                    "competition_id",
                    "competition_name",
                    "season_id",
                    "season_name",
                    "match_date",
                    "body_part",
                    "distance_units",
                    "goal",
                    "statsbomb_xg",
                )
                if column in data
            ]
            predictions = data.iloc[test_index][prediction_columns].copy()
            predictions["y_true"] = y_test.to_numpy()
            predictions["y_probability"] = probabilities
            predictions.to_csv(
                REPORTS / f"{name}_{kind}_test_predictions.csv", index=False
            )
        else:
            evaluation["validation"] = (
                "not_available: fewer than three matches or no class-balanced "
                "match holdout; sample metrics would be misleading"
            )
            warnings.warn(
                f"{name} has no valid match-based holdout; "
                "the saved model will be a prototype, not a validated model.",
                stacklevel=2,
            )

        final_model = _model_pipeline(
            numeric, categorical, kind, settings["modeling"]["random_seed"]
        )
        final_model.fit(x, y)
        artifact = {
            "model": final_model,
            "features": numeric + categorical,
            "dataset": name,
            "model_kind": kind,
            "validation": evaluation["validation"],
        }
        joblib.dump(artifact, MODELS / f"{name}_{kind}_final.joblib")
        results.append(evaluation)
    return results


def _evaluate_metrica_match(match_id: str, settings: dict[str, Any]) -> None:
    shots = pd.read_csv(PROCESSED / "metrica_shots.csv", low_memory=False)
    if "match_id" not in shots:
        raise ValueError("Metrica shot data has no match_id column.")
    match_ids = shots["match_id"].astype(str)
    test = shots[match_ids == match_id].copy()
    train = shots[match_ids != match_id].copy()
    if test.empty:
        raise ValueError(f"No Metrica shots found for match {match_id}.")
    if train["match_id"].nunique() < 2:
        raise ValueError(
            "At least two other Metrica matches are required for held-out testing."
        )
    if train["goal"].nunique() != 2:
        raise ValueError("The other Metrica matches must contain both goal classes.")
    if test["goal"].nunique() != 2:
        warnings.warn(
            f"{match_id} has only one shot outcome class; ROC AUC will be unavailable.",
            stacklevel=2,
        )
    missing_features = [column for column in METRICA_FEATURES if column not in shots]
    if missing_features:
        raise ValueError(f"Metrica dataset is missing features: {missing_features}")

    nonshot_path = PROCESSED / "metrica_nonshot_opportunities.csv"
    nonshots = pd.read_csv(nonshot_path, low_memory=False)
    if "match_id" not in nonshots:
        raise ValueError("Metrica non-shot data has no match_id column.")
    match_nonshots = nonshots[nonshots["match_id"].astype(str) == match_id].copy()
    missing_features = [
        column for column in METRICA_FEATURES if column not in match_nonshots
    ]
    if missing_features:
        raise ValueError(f"Metrica non-shot data is missing features: {missing_features}")

    seed = settings["modeling"]["random_seed"]
    predictions: list[pd.DataFrame] = []
    model_metrics = []
    selected_model = None
    for kind in ("logistic_regression", "xgboost"):
        model = _model_pipeline(METRICA_FEATURES, [], kind, seed)
        model.fit(train[METRICA_FEATURES], train["goal"].astype(int))
        probabilities = model.predict_proba(test[METRICA_FEATURES])[:, 1]
        prediction_rows = test[
            [
                column
                for column in ("match_id", "event_id", "player_id", "team", "goal")
                if column in test
            ]
        ].copy()
        prediction_rows["model"] = kind
        prediction_rows["predicted_xg"] = probabilities
        predictions.append(prediction_rows)
        model_metrics.append(
            {
                "model": kind,
                "metrics": _metrics(test["goal"].astype(int), probabilities),
            }
        )
        if kind == settings["modeling"]["selected_metrica_model"]:
            selected_model = model

    if selected_model is None:
        raise ValueError("Configured Metrica model is not supported.")
    if match_nonshots.empty:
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
        match_nonshots["counterfactual_xg"] = selected_model.predict_proba(
            match_nonshots[METRICA_FEATURES]
        )[:, 1]
        unique_opportunities = (
            match_nonshots.sort_values("counterfactual_xg", ascending=False)
            .drop_duplicates(["match_id", "possession_id"])
        )
        rankings = (
            unique_opportunities.groupby(["player_id", "team"], as_index=False)
            .agg(
                opportunity_count=("possession_id", "count"),
                total_counterfactual_xg=("counterfactual_xg", "sum"),
                mean_counterfactual_xg=("counterfactual_xg", "mean"),
            )
            .sort_values("total_counterfactual_xg", ascending=False, ignore_index=True)
        )

    match_slug = re.sub(r"[^A-Za-z0-9_-]", "_", match_id)
    report_path = REPORTS / f"metrica_{match_slug}_heldout_metrics.json"
    predictions_path = REPORTS / f"metrica_{match_slug}_shot_predictions.csv"
    rankings_path = PLAYER_RANKINGS / f"metrica_{match_slug}_heldout_opportunities.csv"
    report = {
        "test_match": match_id,
        "training_matches": sorted(train["match_id"].astype(str).unique().tolist()),
        "training_shots": int(len(train)),
        "test_shots": int(len(test)),
        "test_goals": int(test["goal"].sum()),
        "selected_metrica_model": settings["modeling"]["selected_metrica_model"],
        "metrics": model_metrics,
        "scored_nonshot_observations": int(len(match_nonshots)),
        "unique_possession_opportunities": int(len(unique_opportunities)),
    }
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
    pd.concat(predictions, ignore_index=True).to_csv(predictions_path, index=False)
    rankings.to_csv(rankings_path, index=False)
    print(f"Held-out evaluation saved to {report_path}")
    print(f"Game opportunity rankings saved to {rankings_path}")


def main() -> None:
    ensure_directories()
    settings = load_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--test-match",
        help=(
            "Evaluate one Metrica match using models trained only on the other "
            "configured matches."
        ),
    )
    args = parser.parse_args()
    if args.test_match:
        try:
            _evaluate_metrica_match(args.test_match, settings)
        except (OSError, ValueError, KeyError) as error:
            print(f"Metrica match evaluation failed: {error}", file=sys.stderr)
            raise SystemExit(1) from error
        return
    try:
        metrics = []
        metrics.extend(
            _train_dataset(
                "statsbomb",
                PROCESSED / "statsbomb_shots.csv",
                STATSBOMB_NUMERIC_FEATURES,
                STATSBOMB_CATEGORICAL_FEATURES,
                settings,
            )
        )
        metrics.extend(
            _train_dataset(
                "metrica",
                PROCESSED / "metrica_shots.csv",
                METRICA_FEATURES,
                [],
                settings,
            )
        )
        with (REPORTS / "model_metrics.json").open("w", encoding="utf-8") as file:
            json.dump(metrics, file, indent=2)
    except (OSError, ValueError, KeyError) as error:
        print(f"Model training failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    for result in metrics:
        print(
            f"{result['dataset']} / {result['model']}: "
            f"{result['rows']:,} shots, {result['unique_matches']} matches, "
            f"validation={result['validation']}"
        )


if __name__ == "__main__":
    main()
