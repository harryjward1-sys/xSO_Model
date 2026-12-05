"""Score shot events from external providers with the trained StatsBomb model."""

from __future__ import annotations

import joblib
import pandas as pd

if __package__:
    from .pipeline_utils import MODELS, load_settings
else:
    from pipeline_utils import MODELS, load_settings


def score_shots(shots: pd.DataFrame) -> pd.DataFrame:
    settings = load_settings()
    model_name = settings["modeling"]["selected_statsbomb_model"]
    artifact_path = MODELS / f"statsbomb_{model_name}_final.joblib"
    if not artifact_path.exists():
        raise FileNotFoundError(
            f"Train the StatsBomb model before scoring external shots: {artifact_path}"
        )
    artifact = joblib.load(artifact_path)
    features = artifact["features"]
    missing_features = [name for name in features if name not in shots]
    if missing_features:
        raise ValueError(f"Shot data is missing model features: {missing_features}")
    scored = shots.copy()
    if scored.empty:
        scored["model_xg"] = pd.Series(dtype=float)
    else:
        scored["model_xg"] = artifact["model"].predict_proba(scored[features])[:, 1]
    return scored
