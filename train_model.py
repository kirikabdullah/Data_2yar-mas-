import pandas as pd
import numpy as np
import lightgbm as lgb
from pathlib import Path
import time

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR

TARGET_POLLUTANTS = ["pm25", "pm10", "so2", "no2", "co", "o3"]
HORIZONS          = [3, 6, 12, 24, 48]
TARGET_COLUMNS    = [f"target_{p}_{h}h" for p in TARGET_POLLUTANTS for h in HORIZONS]

def get_horizon_params(horizon):
    """Return specific LightGBM hyperparameters based on the prediction horizon."""
    base_params = {
        'objective': 'mae',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'n_jobs': -1,
        'verbose': -1,
        'random_state': 42,
        'feature_fraction': 0.8,
    }
    
    if horizon in [3, 6]:
        # Standard parameters for short horizons
        base_params.update({
            'learning_rate': 0.03,
            'num_leaves': 63,
            'lambda_l1': 0.0,
            'lambda_l2': 0.0,
        })
    elif horizon == 12:
        # Slight regularization
        base_params.update({
            'learning_rate': 0.02,
            'num_leaves': 63,
            'lambda_l1': 0.5,
            'lambda_l2': 0.5,
        })
    elif horizon == 24:
        # Medium regularization
        base_params.update({
            'learning_rate': 0.02,
            'num_leaves': 63,
            'lambda_l1': 1.0,
            'lambda_l2': 1.0,
            'min_data_in_leaf': 100,
        })
    elif horizon == 48:
        # High regularization to prevent overfitting on noisy distant targets
        base_params.update({
            'learning_rate': 0.02,
            'num_leaves': 31,
            'lambda_l1': 2.0,
            'lambda_l2': 2.0,
            'min_data_in_leaf': 150,
        })
        
    return base_params

def create_features(df):
    """Engineer advanced lag and trend features."""
    df = df.copy()
    
    # Calculate trend features from existing lags
    for p in TARGET_POLLUTANTS:
        if f"{p}_lag_1h" in df.columns and f"{p}_lag_3h" in df.columns:
            df[f"{p}_trend_1_3"] = df[f"{p}_lag_1h"] - df[f"{p}_lag_3h"]
        if f"{p}_lag_3h" in df.columns and f"{p}_lag_6h" in df.columns:
            df[f"{p}_trend_3_6"] = df[f"{p}_lag_3h"] - df[f"{p}_lag_6h"]
        if f"{p}_lag_6h" in df.columns and f"{p}_lag_12h" in df.columns:
            df[f"{p}_trend_6_12"] = df[f"{p}_lag_6h"] - df[f"{p}_lag_12h"]
            
        # Ratio features (current lag over rolling mean)
        # Using a small epsilon to avoid division by zero
        eps = 1e-5
        if f"{p}_lag_1h" in df.columns and f"{p}_rolling_6h_mean" in df.columns:
            df[f"{p}_ratio_1_6"] = df[f"{p}_lag_1h"] / (df[f"{p}_rolling_6h_mean"] + eps)
            
    return df

def main():
    print("Loading data...")
    start_time = time.time()
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")
    
    # Feature Engineering
    train["datetime"] = pd.to_datetime(train["datetime"])
    test["datetime"] = pd.to_datetime(test["datetime"])
    
    # Sort train by station and datetime to correctly compute 24h/48h lags
    train = train.sort_values(by=["station", "datetime"]).reset_index(drop=True)
    
    # Create 24h and 48h lag features for train data
    raw_pollutants = ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3"]
    for p in raw_pollutants:
        col_name = p.lower()
        train[f"{col_name}_lag_24h"] = train.groupby("station")[p].shift(24)
        train[f"{col_name}_lag_48h"] = train.groupby("station")[p].shift(48)
        
        # Test data is sparse, so we initialize with NaNs (LightGBM handles them well)
        test[f"{col_name}_lag_24h"] = np.nan
        test[f"{col_name}_lag_48h"] = np.nan
    
    # Apply trend feature engineering
    train = create_features(train)
    test = create_features(test)
    
    # Categorical features
    for col in ["station", "wd"]:
        train[col] = train[col].astype("category")
        test[col] = test[col].astype("category")
        
    print(f"Data loaded and engineered in {time.time() - start_time:.2f}s")
    
    # Define features
    exclude_cols = ["row_id", "datetime"] + TARGET_COLUMNS
    features = [c for c in train.columns if c not in exclude_cols]
    print(f"Number of features: {len(features)}")
    
    # Split validation (85/15 time split)
    cutoff = train["datetime"].quantile(0.85)
    train_idx = train["datetime"] <= cutoff
    val_idx = train["datetime"] > cutoff
    
    submission = test[["row_id"]].copy()
    
    for target in TARGET_COLUMNS:
        print(f"\n--- Training for {target} ---")
        
        # Parse horizon from target name (e.g., 'target_pm25_12h' -> 12)
        horizon = int(target.split("_")[-1].replace("h", ""))
        params = get_horizon_params(horizon)
        
        valid_train = train[train_idx & train[target].notna()]
        valid_val = train[val_idx & train[target].notna()]
        
        X_train = valid_train[features]
        y_train = valid_train[target]
        
        X_val = valid_val[features]
        y_val = valid_val[target]
        
        train_data = lgb.Dataset(X_train, label=y_train, categorical_feature=["station", "wd"])
        val_data = lgb.Dataset(X_val, label=y_val, reference=train_data, categorical_feature=["station", "wd"])
        
        # Train model with increased boosting rounds
        model = lgb.train(
            params,
            train_data,
            num_boost_round=3000,
            valid_sets=[train_data, val_data],
            callbacks=[lgb.early_stopping(stopping_rounds=150, verbose=False),
                       lgb.log_evaluation(period=200)]
        )
        
        # Predict on test
        preds = model.predict(test[features], num_iteration=model.best_iteration)
        # Ensure non-negative predictions
        preds = np.clip(preds, 0, None)
        submission[target] = preds
        
        # Free memory
        del valid_train, valid_val, X_train, y_train, X_val, y_val, train_data, val_data
    
    output_path = BASE_DIR / "submission.csv"
    submission.to_csv(output_path, index=False)
    print(f"\nSuccessfully wrote submission to {output_path}")

if __name__ == "__main__":
    main()
