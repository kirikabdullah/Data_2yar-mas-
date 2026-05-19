from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR

TARGET_POLLUTANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
HORIZONS          = [3, 6, 12, 24, 48]
TARGET_COLUMNS    = [f"target_{p}_{h}h" for p in TARGET_POLLUTANTS for h in HORIZONS]


def fit_medians(
    train: pd.DataFrame, target: str
) -> tuple[pd.Series, pd.Series, float]:
    """Return (station+hour median, station median, global median) for one target."""
    valid = train[train[target].notna()]
    station_hour   = valid.groupby(["station", "hour"])[target].median()
    station        = valid.groupby("station")[target].median()
    global_median  = float(valid[target].median())
    return station_hour, station, global_median


def predict_medians(
    frame: pd.DataFrame,
    station_hour: pd.Series,
    station: pd.Series,
    global_median: float,
) -> pd.Series:
    """Predict using station+hour median with station and global fallbacks."""
    lookup = frame[["station", "hour"]].reset_index(drop=True)
    preds  = lookup.merge(
        station_hour.rename("pred").reset_index(),
        on=["station", "hour"],
        how="left",
    )["pred"]
    station_fb = lookup["station"].map(station)
    return preds.fillna(station_fb).fillna(global_median).clip(lower=0)


def station_avg_mae(df: pd.DataFrame, target: str, preds: pd.Series) -> float:
    scored = df[["station", target]].copy()
    scored["ae"] = (scored[target] - preds.to_numpy()).abs()
    return float(scored.groupby("station")["ae"].mean().mean())


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write a valid multi-pollutant multi-horizon submission."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=BASE_DIR / "baseline_submission.csv",
    )
    args = parser.parse_args()

    train = pd.read_csv(DATA_DIR / "train.csv")
    test  = pd.read_csv(DATA_DIR / "test.csv")

    train["datetime"] = pd.to_datetime(train["datetime"])
    cutoff    = train["datetime"].quantile(0.85)
    fit_train = train[train["datetime"] <= cutoff].copy()
    val       = train[train["datetime"] > cutoff].copy()

    submission = test[["row_id"]].copy()

    for target in TARGET_COLUMNS:
        sh, s, gm = fit_medians(fit_train, target)
        val_preds  = predict_medians(val, sh, s, gm)
        val_scored = val[["station", target]].reset_index(drop=True).copy()
        val_scored["prediction"] = val_preds.to_numpy()
        val_valid = val_scored[val_scored[target].notna()]
        if len(val_valid) > 0:
            mae = station_avg_mae(val_valid, target, val_valid["prediction"])
            print(f"{target}: holdout_station_avg_mae={mae:.4f}")

        # Refit on full train for final predictions
        sh, s, gm = fit_medians(train, target)
        submission[target] = predict_medians(test, sh, s, gm).values

    args.output.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(args.output, index=False)
    print(f"wrote_submission={args.output}")
    print(f"submission_columns={list(submission.columns)}")


if __name__ == "__main__":
    main()
