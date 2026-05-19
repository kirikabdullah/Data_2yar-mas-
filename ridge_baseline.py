from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge


BASE_DIR = Path(__file__).resolve().parent

TARGET_POLLUTANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
HORIZONS = [3, 6, 12, 24, 48]
TARGET_COLUMNS = [f"target_{pollutant}_{horizon}h" for pollutant in TARGET_POLLUTANTS for horizon in HORIZONS]


def load_metric_scales(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {key: float(value) for key, value in payload["pollutant_scales"].items()}


def preprocess_features(
    frame: pd.DataFrame,
    *,
    feature_columns: list[str],
    training_columns: pd.Index | None = None,
    fill_values: pd.Series | None = None,
) -> tuple[pd.DataFrame, pd.Index, pd.Series]:
    features = frame[feature_columns].copy()
    features["wd"] = features["wd"].fillna("NA")
    features = pd.get_dummies(features, columns=["station", "wd"], dummy_na=False)

    if training_columns is None:
        training_columns = features.columns
    else:
        features = features.reindex(columns=training_columns, fill_value=0)

    if fill_values is None:
        fill_values = features.median(numeric_only=True)

    features = features.fillna(fill_values)
    return features, training_columns, fill_values


def normalized_equal_pollutant_mae(
    truth: pd.DataFrame,
    preds: pd.DataFrame,
    scales: dict[str, float],
) -> tuple[float, dict[str, float]]:
    scored = truth[["station", *TARGET_COLUMNS]].reset_index(drop=True)
    preds = preds[TARGET_COLUMNS].reset_index(drop=True)
    pollutant_scores: dict[str, float] = {}

    for pollutant in TARGET_POLLUTANTS:
        horizon_scores = []
        for horizon in HORIZONS:
            target = f"target_{pollutant}_{horizon}h"
            valid_mask = scored[target].notna().to_numpy()
            errors = np.abs(
                scored.loc[valid_mask, target].to_numpy()
                - preds.loc[valid_mask, target].to_numpy()
            )
            station_scores = (
                pd.DataFrame(
                    {
                        "station": scored.loc[valid_mask, "station"].to_numpy(),
                        "ae": errors,
                    }
                )
                .groupby("station", observed=True)["ae"]
                .mean()
                .mean()
            )
            horizon_scores.append(float(station_scores) / scales[pollutant])

        pollutant_scores[pollutant] = float(np.mean(horizon_scores))

    overall = float(np.mean(list(pollutant_scores.values())))
    return overall, pollutant_scores


def fit_predict_per_target(
    train_features: pd.DataFrame,
    train_targets: pd.DataFrame,
    predict_features: pd.DataFrame,
    *,
    alpha: float,
) -> pd.DataFrame:
    predictions = pd.DataFrame(index=predict_features.index)

    for target in TARGET_COLUMNS:
        valid_mask = train_targets[target].notna().to_numpy()
        model = Ridge(alpha=alpha, random_state=42)
        model.fit(train_features.loc[valid_mask], train_targets.loc[valid_mask, target])
        predictions[target] = np.clip(model.predict(predict_features), 0, None)

    return predictions


def run_validation(
    train: pd.DataFrame,
    *,
    alpha: float,
    holdout_quantile: float,
    scales: dict[str, float],
) -> None:
    cutoff = train["datetime"].quantile(holdout_quantile)
    fit_train = train[train["datetime"] <= cutoff].copy()
    holdout = train[train["datetime"] > cutoff].copy()

    feature_columns = [column for column in train.columns if column not in {"row_id", "datetime", *TARGET_COLUMNS}]
    fit_features, training_columns, fill_values = preprocess_features(
        fit_train,
        feature_columns=feature_columns,
    )
    holdout_features, _, _ = preprocess_features(
        holdout,
        feature_columns=feature_columns,
        training_columns=training_columns,
        fill_values=fill_values,
    )

    holdout_predictions = fit_predict_per_target(
        fit_features,
        fit_train[TARGET_COLUMNS],
        holdout_features,
        alpha=alpha,
    )

    overall_score, pollutant_scores = normalized_equal_pollutant_mae(
        holdout,
        holdout_predictions,
        scales,
    )
    print(f"holdout_cutoff={cutoff}")
    print(f"holdout_rows={len(holdout)}")
    print(f"holdout_normalized_equal_pollutant_mae={overall_score:.6f}")
    for pollutant, score in pollutant_scores.items():
        print(f"holdout_{pollutant}_score={score:.6f}")


def build_submission(
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    alpha: float,
) -> pd.DataFrame:
    feature_columns = [column for column in train.columns if column not in {"row_id", "datetime", *TARGET_COLUMNS}]
    train_features, training_columns, fill_values = preprocess_features(
        train,
        feature_columns=feature_columns,
    )
    test_features, _, _ = preprocess_features(
        test,
        feature_columns=feature_columns,
        training_columns=training_columns,
        fill_values=fill_values,
    )

    predictions = fit_predict_per_target(
        train_features,
        train[TARGET_COLUMNS],
        test_features,
        alpha=alpha,
    )

    submission = pd.concat([test[["row_id"]].reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
    return submission[["row_id", *TARGET_COLUMNS]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a ridge baseline for the FIRST Datathon air-quality task.",
    )
    parser.add_argument("--train", type=Path, default=BASE_DIR / "train.csv")
    parser.add_argument("--test", type=Path, default=BASE_DIR / "test.csv")
    parser.add_argument("--metric-scales", type=Path, default=BASE_DIR / "metric_scales.json")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "ridge_submission.csv")
    parser.add_argument("--alpha", type=float, default=0.01)
    parser.add_argument("--holdout-quantile", type=float, default=0.85)
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip time-based holdout validation and only train on full data.",
    )
    args = parser.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    train["datetime"] = pd.to_datetime(train["datetime"])
    test["datetime"] = pd.to_datetime(test["datetime"])

    scales = load_metric_scales(args.metric_scales)
    if not args.skip_validation:
        run_validation(
            train,
            alpha=args.alpha,
            holdout_quantile=args.holdout_quantile,
            scales=scales,
        )

    submission = build_submission(
        train,
        test,
        alpha=args.alpha,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote_submission={args.output}")


if __name__ == "__main__":
    main()
