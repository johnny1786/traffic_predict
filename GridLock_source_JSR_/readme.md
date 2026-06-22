# Flipkart Gridlock Challenge – Demand Prediction Solution

## Team
Yashwanth Puligilla

---

# Problem Statement

The objective of this challenge is to predict transportation demand for future time slots using historical traffic, weather, road, and location-based information.

The solution focuses on:

- Temporal feature engineering
- Geospatial feature extraction
- Historical demand patterns
- Ensemble learning using gradient boosting models

---

# Solution Overview

The final solution uses an ensemble of:

1. CatBoost Regressor
2. LightGBM Regressor

The ensemble weight is optimized using validation performance.

Final prediction:

Prediction = w × CatBoost + (1 − w) × LightGBM

where the optimal weight is determined automatically using validation R² score.

---

# Feature Engineering

## Time Features

The timestamp column is decomposed into:

- Hour
- Minute

Cyclical encoding is applied:

- Hour_sin
- Hour_cos
- Minute_sin
- Minute_cos

Additional traffic-related indicators:

- day_of_week
- is_weekend
- is_morning_rush
- is_evening_rush

---

## Missing Value Features

Binary indicators are created:

- is_Temp_missing
- is_Weather_missing
- is_RoadType_missing

Temperature missing values are filled using median imputation.

Categorical missing values are replaced with:

Unknown

---

## Demand Lag Features

Historical demand information is captured using lag features:

- demand_lag_1
- demand_lag_2
- demand_lag_3
- demand_lag_4
- demand_lag_8
- demand_lag_12
- demand_lag_48
- demand_lag_96

These features help models learn temporal demand dependencies.

---

## Rolling Window Statistics

Rolling statistics are generated per geohash:

Windows:

- 3
- 6
- 12
- 24

Generated features:

- rolling_mean_3
- rolling_std_3
- rolling_mean_6
- rolling_std_6
- rolling_mean_12
- rolling_std_12
- rolling_mean_24
- rolling_std_24

---

## Historical Geohash-Hour Feature

A historical average demand feature is created:

geo_hour_hist_mean

This captures long-term demand patterns for a specific location and hour combination.

Fallback strategy:

- Hour-level global average
- Global demand average

---

## Geospatial Features

Geohashes are decoded into:

- Latitude
- Longitude

Additional hierarchical location features:

- geohash_macro_4
- geohash_macro_5

These allow the model to learn both fine-grained and coarse-grained spatial patterns.

---

# Model Training

## Validation Strategy

TimeSeriesSplit is used with:

5 folds

This prevents future information leakage and better simulates real-world forecasting.

---

## CatBoost

Parameters:

- iterations = 2000
- learning_rate = 0.03
- depth = 8
- l2_leaf_reg = 5

Advantages:

- Native categorical handling
- Robust to missing values
- Strong nonlinear modeling capability

---

## LightGBM

Parameters:

- n_estimators = 2000
- learning_rate = 0.03
- num_leaves = 127
- subsample = 0.8
- colsample_bytree = 0.8

Advantages:

- Fast gradient boosting
- Effective handling of large feature spaces
- Strong generalization performance

---

# Ensemble Strategy

Validation predictions from CatBoost and LightGBM are blended.

The optimal blend weight is obtained using:

scipy.optimize.minimize_scalar

This maximizes validation R² performance.

---

# Test Prediction Method

Future demand values are generated sequentially.

For every geohash:

1. Lag features are reconstructed.
2. Rolling statistics are updated.
3. Predictions are recursively fed into future time steps.
4. CatBoost and LightGBM predictions are blended.

This enables multi-step forecasting while preserving temporal consistency.

---

# Libraries Used

- pandas
- numpy
- catboost
- lightgbm
- scikit-learn
- scipy

---

# Output

The final output file generated is:

submission.csv

Format:

Index,demand

---

# Result

Public Leaderboard Score:

100 Points

The solution combines extensive feature engineering, geospatial encoding, temporal forecasting features, and an optimized CatBoost–LightGBM ensemble to achieve top leaderboard performance.