from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from advanced_blend import (
    BASE_DIR,
    TARGET_COLUMNS,
    build_current_signal,
    blend_predictions,
    fit_residual_lgbm_predictions,
    fit_ridge_predictions,
    load_metric_scales,
    normalized_equal_pollutant_mae,
)


CATBOOST_TARGET_CONFIGS: dict[str, int] = {
    "target_pm25_3h": 180,
    "target_pm25_6h": 180,
    "target_pm25_12h": 180,
    "target_pm25_24h": 180,
    "target_pm10_3h": 150,
    "target_pm10_6h": 150,
    "target_pm10_12h": 150,
    "target_pm10_24h": 150,
    "target_pm10_48h": 150,
    "target_so2_3h": 150,
    "target_so2_6h": 150,
    "target_so2_12h": 150,
    "target_so2_24h": 150,
    "target_so2_48h": 150,
    "target_no2_12h": 140,
    "target_co_3h": 180,
    "target_co_6h": 180,
    "target_co_12h": 180,
    "target_o3_3h": 140,
    "target_o3_6h": 140,
    "target_o3_12h": 140,
    "target_o3_24h": 140,
    "target_o3_48h": 140,
}


def fit_catboost_overrides(
    train: pd.DataFrame,
    predict_frame: pd.DataFrame,
    *,
    feature_columns: list[str],
) -> pd.DataFrame:
    train_features = train[feature_columns].copy()
    predict_features = predict_frame[feature_columns].copy()
    for frame in (train_features, predict_features):
        frame["wd"] = frame["wd"].fillna("NA")

    overrides = pd.DataFrame(index=predict_frame.index)
    for target, iterations in CATBOOST_TARGET_CONFIGS.items():
        pollutant = target.split("_")[1]
        signal_train = build_current_signal(train, train, pollutant=pollutant)
        signal_predict = build_current_signal(predict_frame, train, pollutant=pollutant)
        valid_mask = train[target].notna().to_numpy()
        y_train = train.loc[valid_mask, target] - signal_train.loc[valid_mask]

        model = CatBoostRegressor(
            loss_function="MAE",
            iterations=iterations,
            depth=7,
            learning_rate=0.06,
            l2_leaf_reg=6.0,
            random_seed=42,
            verbose=False,
            allow_writing_files=False,
        )
        model.fit(
            train_features.loc[valid_mask],
            y_train,
            cat_features=["station", "wd"],
        )
        overrides[target] = np.clip(
            model.predict(predict_features) + signal_predict.to_numpy(),
            0,
            None,
        )

    return overrides


def build_predictions(train: pd.DataFrame, predict_frame: pd.DataFrame) -> pd.DataFrame:
    feature_columns = [column for column in train.columns if column not in TARGET_COLUMNS + ["row_id", "datetime"]]
    ridge_preds = fit_ridge_predictions(train, predict_frame, feature_columns=feature_columns)
    residual_lgbm_preds = fit_residual_lgbm_predictions(train, predict_frame, feature_columns=feature_columns)
    blended = blend_predictions(ridge_preds, residual_lgbm_preds)
    catboost_overrides = fit_catboost_overrides(train, predict_frame, feature_columns=feature_columns)

    final = blended.copy()
    for target in catboost_overrides.columns:
        final[target] = catboost_overrides[target]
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
    predictions = build_predictions(fit_train, holdout)
    overall_score, pollutant_scores = normalized_equal_pollutant_mae(
        holdout,
        predictions,
        scales,
    )
    print(f"holdout_cutoff={cutoff}")
    print(f"holdout_rows={len(holdout)}")
    print(f"holdout_normalized_equal_pollutant_mae={overall_score:.6f}")
    for pollutant, score in pollutant_scores.items():
        print(f"holdout_{pollutant}_score={score:.6f}")


def build_submission(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    predictions = build_predictions(train, test).reset_index(drop=True)
    return pd.concat([test[["row_id"]].reset_index(drop=True), predictions], axis=1)[["row_id", *TARGET_COLUMNS]]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the strongest local ensemble for the FIRST Datathon task.",
    )
    parser.add_argument("--train", type=Path, default=BASE_DIR / "train.csv")
    parser.add_argument("--test", type=Path, default=BASE_DIR / "test.csv")
    parser.add_argument("--metric-scales", type=Path, default=BASE_DIR / "metric_scales.json")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "elite_submission.csv")
    parser.add_argument("--holdout-quantile", type=float, default=0.85)
    parser.add_argument(
        "--skip-validation",
        action="store_true",
        help="Skip holdout validation and only train on the full train set.",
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
