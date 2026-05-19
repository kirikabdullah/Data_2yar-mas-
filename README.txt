FIRST_Datathon: Multi-Pollutant Air Quality Forecasting
============================================================

Goal
----

Predict future concentrations of 6 air pollutants for 12 Beijing air-quality
monitoring stations.

Targets
-------

There are 30 target columns:

  6 pollutants x 5 forecast horizons

Pollutants:

  PM2.5, PM10, SO2, NO2, CO, O3

Horizons:

  3 hours ahead, 6 hours ahead, 12 hours ahead, 24 hours ahead, 48 hours ahead

Column naming pattern:

  target_<pollutant>_<horizon>h

Examples:

  target_pm25_3h
  target_pm10_24h
  target_o3_48h

Files
-----

data/train.csv
  Training rows. Includes all feature columns and all 30 target columns.

data/test.csv
  Sparse test forecast origins. Same feature columns as train.csv, with all
  target columns hidden.

data/sample_submission.csv
  Required submission format. Contains row_id plus all 30 target columns.

starter_baseline.py
  Simple station+hour median baseline that writes a valid submission.

metric.txt
  Metric definition and submission validation rules. The official metric is
  normalized_equal_pollutant_mae: equal station, horizon, and pollutant
  weighting, lower is better.

metric_scales.json
  Fixed public-train pollutant IQR scales used by the official metric.

Feature Columns
---------------

Identifiers:

  row_id, datetime, station

Calendar:

  year, month, day, hour, dayofweek, is_weekend

Current readings:

  PM2.5, PM10, SO2, NO2, CO, O3

Weather:

  TEMP, PRES, DEWP, RAIN, WSPM, wd

Lag features, per pollutant:

  <pollutant>_lag_1h
  <pollutant>_lag_3h
  <pollutant>_lag_6h
  <pollutant>_lag_12h

Rolling features, per pollutant:

  <pollutant>_rolling_6h_mean
  <pollutant>_rolling_12h_mean

All lag and rolling features are shift-safe and use only information available
at or before the forecast origin. Test rows are sparse forecast origins with at
least 61 hours between public rows for the same station. This prevents both
forward and reverse leakage: a later public test row cannot reveal an earlier
row's hidden 48-hour target through current, lag, or rolling features.

Submission Format
-----------------

Submit a CSV with exactly 31 columns:

  row_id,
  target_pm25_3h, target_pm25_6h, target_pm25_12h, target_pm25_24h, target_pm25_48h,
  target_pm10_3h, target_pm10_6h, target_pm10_12h, target_pm10_24h, target_pm10_48h,
  target_so2_3h, target_so2_6h, target_so2_12h, target_so2_24h, target_so2_48h,
  target_no2_3h, target_no2_6h, target_no2_12h, target_no2_24h, target_no2_48h,
  target_co_3h, target_co_6h, target_co_12h, target_co_24h, target_co_48h,
  target_o3_3h, target_o3_6h, target_o3_12h, target_o3_24h, target_o3_48h

All predictions must be numeric and non-negative. Use sample_submission.csv for
exact row_id values and column order.

Rules
-----

- Use only files in this public package plus your own workspace.
- Do not use external copies of this dataset or any labels outside this package.
- Do not attempt to infer hidden labels from file ordering or the public source.
- You may create additional lag, rolling, calendar, station, and interaction
  features from the public training rows.
- Do not use future target values as features.

Quick Start
-----------

From this directory:

  python starter_baseline.py --output my_submission.csv

The starter requires Python with pandas installed. It is intentionally simple so
you can replace it with your own modeling workflow.
