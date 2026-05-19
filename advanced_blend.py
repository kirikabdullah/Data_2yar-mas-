from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge


BASE_DIR = Path(__file__).resolve().parent

TARGET_POLLUTANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
HORIZONS = [3, 6, 12, 24, 48]
TARGET_COLUMNS = [f"target_{pollutant}_{horizon}h" for pollutant in TARGET_POLLUTANTS for horizon in HORIZONS]
CURRENT_COLUMNS = {
    "pm25": "PM2.5",
    "pm10": "PM10",
    "so2": "SO2",
    "no2": "NO2",
    "co": "CO",
    "o3": "O3",
}
TARGET_BLEND_WEIGHTS = {
    "target_pm25_3h": 0.80,
    "target_pm25_6h": 0.55,
    "target_pm25_12h": 0.55,
    "target_pm25_24h": 0.30,
    "target_pm25_48h": 0.00,
    "target_pm10_3h": 0.60,
    "target_pm10_6h": 0.55,
    "target_pm10_12h": 0.50,
    "target_pm10_24h": 0.50,
    "target_pm10_48h": 0.00,
    "target_so2_3h": 0.95,
    "target_so2_6h": 1.00,
    "target_so2_12h": 0.95,
    "target_so2_24h": 0.55,
    "target_so2_48h": 0.20,
    "target_no2_3h": 1.00,
    "target_no2_6h": 0.90,
    "target_no2_12h": 0.60,
    "target_no2_24h": 0.40,
    "target_no2_48h": 0.00,
    "target_co_3h": 0.80,
    "target_co_6h": 0.70,
    "target_co_12h": 0.65,
    "target_co_24h": 0.30,
    "target_co_48h": 0.00,
    "target_o3_3h": 1.00,
    "target_o3_6h": 1.00,
    "target_o3_12h": 0.85,
    "target_o3_24h": 0.55,
    "target_o3_48h": 0.40,
}
LGBM_PARAMS = {
    "n_estimators": 250,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_samples": 40,
    "reg_lambda": 1.0,
    "objective": "regression",
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}


def load_metric_scales(path: Path) -> dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {key: float(value) for key, value in payload["pollutant_scales"].items()}


def preprocess_ridge_features(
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


def preprocess_lgbm_features(frame: pd.DataFrame, *, feature_columns: list[str]) -> pd.DataFrame:
    features = frame[feature_columns].copy()
    features["station"] = features["station"].astype("category")
    features["wd"] = features["wd"].fillna("NA").astype("category")
    return features


def build_current_signal(
    frame: pd.DataFrame,
    train: pd.DataFrame,
    *,
    pollutant: str,
) -> pd.Series:
    current_column = CURRENT_COLUMNS[pollutant]
    lag_1h = f"{pollutant}_lag_1h"
    lag_3h = f"{pollutant}_lag_3h"
    rolling_6h = f"{pollutant}_rolling_6h_mean"
    rolling_12h = f"{pollutant}_rolling_12h_mean"

    signal = frame[current_column].copy()
    if lag_1h in frame.columns:
        signal = signal.fillna(frame[lag_1h])
    if lag_3h in frame.columns:
        signal = signal.fillna(frame[lag_3h])
    if rolling_6h in frame.columns:
        signal = signal.fillna(frame[rolling_6h])
    if rolling_12h in frame.columns:
        signal = signal.fillna(frame[rolling_12h])

    station_medians = train.groupby("station", observed=True)[current_column].median()
    global_median = float(train[current_column].median())
    signal = signal.fillna(frame["station"].map(station_medians)).fillna(global_median)
    return signal


def normalized_equal_pollutant_mae(
    truth: pd.DataFrame,
    preds: pd.DataFrame,
    scales: dict[str, float],
) -> tuple[float, dict[str, float]]:
    scored = truth[["station", *TARGET_COLUMNS]].reset_index(drop=True)
    preds = preds[TARGET_COLUMNS].reset_index(drop=True)
    pollutant_scores: dict[str, float] = {}

    for pollutant in TARGET_POLLUTANTS:
        target_scores = []
        for horizon in HORIZONS:
            target = f"target_{pollutant}_{horizon}h"
            valid_mask = scored[target].notna().to_numpy()
            errors = np.abs(
                scored.loc[valid_mask, target].to_numpy()
                - preds.loc[valid_mask, target].to_numpy()
            )
            station_avg = (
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
            target_scores.append(float(station_avg) / scales[pollutant])

        pollutant_scores[pollutant] = float(np.mean(target_scores))

    return float(np.mean(list(pollutant_scores.values()))), pollutant_scores


def fit_ridge_predictions(
    train: pd.DataFrame,
    predict_frame: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> pd.DataFrame:
    train_features, training_columns, fill_values = preprocess_ridge_features(
        train,
        feature_columns=feature_columns,
    )
    predict_features, _, _ = preprocess_ridge_features(
        predict_frame,
        feature_columns=feature_columns,
        training_columns=training_columns,
        fill_values=fill_values,
    )

    predictions = pd.DataFrame(index=predict_frame.index)
    for target in TARGET_COLUMNS:
        valid_mask = train[target].notna().to_numpy()
        model = Ridge(alpha=0.01, random_state=42)
        model.fit(train_features.loc[valid_mask], train.loc[valid_mask, target])
        predictions[target] = np.clip(model.predict(predict_features), 0, None)

    return predictions


def fit_residual_lgbm_predictions(
    train: pd.DataFrame,
    predict_frame: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> pd.DataFrame:
    train_features = preprocess_lgbm_features(train, feature_columns=feature_columns)
    predict_features = preprocess_lgbm_features(predict_frame, feature_columns=feature_columns)

    predictions = pd.DataFrame(index=predict_frame.index)
    for target in TARGET_COLUMNS:
        blend_weight = TARGET_BLEND_WEIGHTS[target]
        if blend_weight <= 0:
            predictions[target] = np.nan
            continue

        pollutant = target.split("_")[1]
        current_column = CURRENT_COLUMNS[pollutant]
        current_signal_train = build_current_signal(train, train, pollutant=pollutant)
        current_signal_predict = build_current_signal(predict_frame, train, pollutant=pollutant)
        valid_mask = (train[target].notna() & current_signal_train.notna()).to_numpy()
        residual = train.loc[valid_mask, target] - current_signal_train.loc[valid_mask]

        model = LGBMRegressor(**LGBM_PARAMS)
        model.fit(
            train_features.loc[valid_mask],
            residual,
            categorical_feature=["station", "wd"],
        )
        predictions[target] = np.clip(
            current_signal_predict.to_numpy() + model.predict(predict_features),
            0,
            None,
        )

    return predictions


def blend_predictions(ridge_preds: pd.DataFrame, residual_preds: pd.DataFrame) -> pd.DataFrame:
    final = pd.DataFrame(index=ridge_preds.index)
    for target in TARGET_COLUMNS:
        weight = TARGET_BLEND_WEIGHTS[target]
        if weight <= 0:
            final[target] = ridge_preds[target]
            continue
        final[target] = ridge_preds[target] * (1 - weight) + residual_preds[target] * weight
    return final


def run_validation(
    train: pd.DataFrame,
    *,
    holdout_quantile: float,
    scales: dict[str, float],
) -> None:
    cutoff = train["datetime"].quantile(holdout_quantile)
    fit_train = train[train["datetime"] <= cutoff].copy()
    holdout = train[train["datetime"] > cutoff].copy()
    feature_columns = [column for column in train.columns if column not in TARGET_COLUMNS + ["row_id", "datetime"]]

    ridge_preds = fit_ridge_predictions(
        fit_train,
        holdout,
        feature_columns=feature_columns,
    )
    residual_preds = fit_residual_lgbm_predictions(
        fit_train,
        holdout,
        feature_columns=feature_columns,
    )
    blended_preds = blend_predictions(ridge_preds, residual_preds)

    overall_score, pollutant_scores = normalized_equal_pollutant_mae(
        holdout,
        blended_preds,
        scales,
    )
    print(f"holdout_cutoff={cutoff}")
    print(f"holdout_rows={len(holdout)}")
    print(f"holdout_normalized_equal_pollutant_mae={overall_score:.6f}")
    for pollutant, score in pollutant_scores.items():
        print(f"holdout_{pollutant}_score={score:.6f}")


def build_submission(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    feature_columns = [column for column in train.columns if column not in TARGET_COLUMNS + ["row_id", "datetime"]]
    ridge_preds = fit_ridge_predictions(
        train,
        test,
        feature_columns=feature_columns,
    )
    residual_preds = fit_residual_lgbm_predictions(
        train,
        test,
        feature_columns=feature_columns,
    )
    blended_preds = blend_predictions(ridge_preds, residual_preds).reset_index(drop=True)
    return pd.concat([test[["row_id"]].reset_index(drop=True), blended_preds], axis=1)[["row_id", *TARGET_COLUMNS]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train a stronger Ridge + LightGBM residual blend for the FIRST Datathon task.",
    )
    parser.add_argument("--train", type=Path, default=BASE_DIR / "train.csv")
    parser.add_argument("--test", type=Path, default=BASE_DIR / "test.csv")
    parser.add_argument("--metric-scales", type=Path, default=BASE_DIR / "metric_scales.json")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "advanced_submission.csv")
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
            holdout_quantile=args.holdout_quantile,
            scales=scales,
        )

    submission = build_submission(train, test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote_submission={args.output}")


if __name__ == "__main__":
    main()
