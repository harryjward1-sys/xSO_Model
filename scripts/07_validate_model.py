"""Summarize held-out performance and plot predicted versus observed xG."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from pipeline_utils import REPORTS, ensure_directories


def _validate_predictions(path: Path) -> dict[str, object] | None:
    if not path.exists():
        return None
    return _validate_predictions_from_frame(pd.read_csv(path))


def _subgroup_metrics(
    dataset: str,
    model: str,
    predictions: pd.DataFrame,
) -> list[dict[str, object]]:
    groups: list[tuple[str, pd.Series]] = []
    if "distance_units" in predictions:
        bands = pd.cut(
            predictions["distance_units"],
            bins=[-float("inf"), 10, 20, 30, float("inf")],
            labels=["under_10", "10_to_20", "20_to_30", "over_30"],
        )
        groups.extend(("distance", bands == label) for label in bands.cat.categories)
    if "body_part" in predictions:
        body_parts = predictions["body_part"].fillna("Unknown")
        groups.extend(("body_part", body_parts == label) for label in body_parts.unique())

    rows = []
    for dimension, mask in groups:
        subset = predictions[mask]
        if len(subset) < 10:
            continue
        y_true = subset["y_true"].astype(int)
        probabilities = subset["y_probability"].clip(1e-8, 1 - 1e-8)
        row: dict[str, object] = {
            "dataset": dataset,
            "model": model,
            "dimension": dimension,
            "group": str(subset[dimension].iloc[0]) if dimension in subset else "",
            "rows": len(subset),
            "brier_score": float(brier_score_loss(y_true, probabilities)),
            "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
            "roc_auc": (
                float(roc_auc_score(y_true, probabilities))
                if y_true.nunique() == 2
                else None
            ),
        }
        if dimension == "distance":
            band = pd.cut(
                subset["distance_units"],
                bins=[-float("inf"), 10, 20, 30, float("inf")],
                labels=["under_10", "10_to_20", "20_to_30", "over_30"],
            )
            row["group"] = str(band.iloc[0])
        elif dimension == "body_part":
            row["group"] = str(subset["body_part"].fillna("Unknown").iloc[0])
        rows.append(row)
    return rows


def main() -> None:
    ensure_directories()
    metrics_path = REPORTS / "model_metrics.json"
    if not metrics_path.exists():
        print("Run 06_train_model.py before validation.", file=sys.stderr)
        raise SystemExit(1)
    with metrics_path.open(encoding="utf-8") as file:
        metrics = json.load(file)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    summaries = []
    subgroup_summaries = []
    season_summaries = []
    plotted = False
    for item in metrics:
        name, kind = item["dataset"], item["model"]
        predictions_path = REPORTS / f"{name}_{kind}_test_predictions.csv"
        summary = _validate_predictions(predictions_path)
        item["heldout_metrics"] = summary
        if summary is None:
            continue
        predictions = pd.read_csv(predictions_path)
        subgroup_summaries.extend(_subgroup_metrics(name, kind, predictions))
        fraction_positive, mean_probability = calibration_curve(
            predictions["y_true"],
            predictions["y_probability"],
            n_bins=10,
            strategy="quantile",
        )
        axis.plot(
            mean_probability,
            fraction_positive,
            marker="o",
            label=f"{name} {kind}",
        )
        plotted = True
        summaries.append(
            {
                "dataset": name,
                "model": kind,
                "heldout_rows": summary["rows"],
                "brier_score": summary["brier_score"],
                "log_loss": summary["log_loss"],
                "roc_auc": summary["roc_auc"],
                "statsbomb_reference_brier": summary.get(
                    "statsbomb_reference_brier"
                ),
                "statsbomb_reference_log_loss": summary.get(
                    "statsbomb_reference_log_loss"
                ),
                "statsbomb_reference_roc_auc": summary.get(
                    "statsbomb_reference_roc_auc"
                ),
            }
        )
        season_predictions_path = (
            REPORTS / f"{name}_{kind}_season_holdout_predictions.csv"
        )
        if season_predictions_path.exists():
            season_predictions = pd.read_csv(season_predictions_path)
            grouping_columns = [
                column
                for column in ("competition_name", "season_name")
                if column in season_predictions
            ]
            if not grouping_columns:
                grouping_columns = [
                    column
                    for column in ("competition_id", "season_id")
                    if column in season_predictions
                ]
            if grouping_columns:
                for selection, subset in season_predictions.groupby(
                    grouping_columns, dropna=False
                ):
                    if not isinstance(selection, tuple):
                        selection = (selection,)
                    heldout_selection = " / ".join(
                        str(value) for value in selection
                    )
                    heldout_summary = _validate_predictions_from_frame(subset)
                    season_summaries.append(
                        {
                            "dataset": name,
                            "model": kind,
                            "heldout_selection": heldout_selection,
                            "heldout_rows": heldout_summary["rows"],
                            "brier_score": heldout_summary["brier_score"],
                            "log_loss": heldout_summary["log_loss"],
                            "roc_auc": heldout_summary["roc_auc"],
                            "statsbomb_reference_brier": heldout_summary.get(
                                "statsbomb_reference_brier"
                            ),
                            "statsbomb_reference_log_loss": heldout_summary.get(
                                "statsbomb_reference_log_loss"
                            ),
                            "statsbomb_reference_roc_auc": heldout_summary.get(
                                "statsbomb_reference_roc_auc"
                            ),
                        }
                    )
    axis.set(
        xlabel="Mean predicted probability",
        ylabel="Observed goal frequency",
        title="Shot model calibration (match-held-out)",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    if plotted:
        axis.legend(loc="best", fontsize="small")
    else:
        axis.text(
            0.5,
            0.5,
            "No valid match-held-out predictions are available.",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )
    fig.tight_layout()
    fig.savefig(REPORTS / "calibration.png", dpi=160)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(REPORTS / "validation_summary.csv", index=False)
    pd.DataFrame(season_summaries).to_csv(
        REPORTS / "validation_seasons.csv", index=False
    )
    pd.DataFrame(subgroup_summaries).to_csv(
        REPORTS / "validation_subgroups.csv", index=False
    )
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    print(f"Validation report written to {REPORTS}")


def _validate_predictions_from_frame(data: pd.DataFrame) -> dict[str, object]:
    y_true = data["y_true"].astype(int)
    probabilities = data["y_probability"].clip(1e-8, 1 - 1e-8)
    result: dict[str, object] = {
        "rows": len(data),
        "brier_score": float(brier_score_loss(y_true, probabilities)),
        "log_loss": float(log_loss(y_true, probabilities, labels=[0, 1])),
        "roc_auc": (
            float(roc_auc_score(y_true, probabilities))
            if y_true.nunique() == 2
            else None
        ),
    }
    if "statsbomb_xg" in data and data["statsbomb_xg"].notna().any():
        reference = data["statsbomb_xg"].clip(1e-8, 1 - 1e-8)
        result["statsbomb_reference_brier"] = float(
            brier_score_loss(y_true, reference)
        )
        result["statsbomb_reference_log_loss"] = float(
            log_loss(y_true, reference, labels=[0, 1])
        )
        result["statsbomb_reference_roc_auc"] = (
            float(roc_auc_score(y_true, reference))
            if y_true.nunique() == 2
            else None
        )
    return result


if __name__ == "__main__":
    main()
