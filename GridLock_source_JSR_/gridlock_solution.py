import pandas as pd
import numpy as np
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import r2_score
from scipy.optimize import minimize_scalar

df = pd.read_csv('dataset/train.csv')
df = df.drop(columns=['Index'], errors='ignore')

def engineer_features(df):
    df = df.copy()
    df[['Hour', 'Minute']] = df['timestamp'].str.split(':', expand=True).astype(int)
    df['Hour_sin']        = np.sin(2 * np.pi * df['Hour']   / 24)
    df['Hour_cos']        = np.cos(2 * np.pi * df['Hour']   / 24)
    df['Minute_sin']      = np.sin(2 * np.pi * df['Minute'] / 60)
    df['Minute_cos']      = np.cos(2 * np.pi * df['Minute'] / 60)
    df['day_of_week']     = df['day'] % 7
    df['is_weekend']      = df['day_of_week'].isin([5, 6]).astype(int)
    df['is_morning_rush'] = df['Hour'].isin([8, 9, 10]).astype(int)
    df['is_evening_rush'] = df['Hour'].isin([17, 18, 19, 20]).astype(int)
    df = df.drop(columns=['timestamp'])
    return df

df = engineer_features(df)
df = df.sort_values(['geohash', 'day', 'Hour', 'Minute']).reset_index(drop=True)

df['is_Temp_missing']     = df['Temperature'].isna().astype(int)
df['is_Weather_missing']  = df['Weather'].isna().astype(int)
df['is_RoadType_missing'] = df['RoadType'].isna().astype(int)

LAG_COLS     = [1, 2, 3, 4, 8, 12, 48, 96]
ROLL_WINDOWS = [3, 6, 12, 24]

def add_lag_features(df):
    g = df.groupby('geohash')['demand']
    for lag in LAG_COLS:
        df[f'demand_lag_{lag}'] = g.shift(lag)
    for win in ROLL_WINDOWS:
        df[f'rolling_mean_{win}'] = g.transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).mean())
        df[f'rolling_std_{win}']  = g.transform(
            lambda x: x.shift(1).rolling(win, min_periods=1).std().fillna(0))
    return df

df = add_lag_features(df)

df['geo_hour_hist_mean'] = df.groupby(['geohash', 'Hour'])['demand'].transform(
    lambda x: x.shift(96).expanding().mean()
)
global_hour_mean   = df.groupby('Hour')['demand'].mean()
global_demand_mean = df['demand'].mean()

df['geo_hour_hist_mean'] = df.apply(
    lambda r: global_hour_mean[r['Hour']] if pd.isna(r['geo_hour_hist_mean'])
              else r['geo_hour_hist_mean'], axis=1
)

def decode_geohash(gh):
    base32 = '0123456789bcdefghjkmnpqrstuvwxyz'
    lat_range, lon_range = [-90.0, 90.0], [-180.0, 180.0]
    is_lon = True
    for char in gh:
        bits = base32.index(char)
        for shift in range(4, -1, -1):
            bit = (bits >> shift) & 1
            if is_lon:
                mid = sum(lon_range) / 2
                lon_range[0 if bit else 1] = mid
            else:
                mid = sum(lat_range) / 2
                lat_range[0 if bit else 1] = mid
            is_lon = not is_lon
    return (sum(lat_range) / 2, sum(lon_range) / 2)

unique_geohashes = df['geohash'].drop_duplicates()
latlon_decoded   = unique_geohashes.apply(decode_geohash)
latlon_df        = pd.DataFrame(latlon_decoded.tolist(), columns=['lat', 'lon'])
latlon_df['geohash'] = unique_geohashes.values
df = df.merge(latlon_df, on='geohash', how='left')

df['geohash_macro_4'] = df['geohash'].str[:4]
df['geohash_macro_5'] = df['geohash'].str[:5]

cat_cols = ['geohash', 'geohash_macro_4', 'geohash_macro_5',
            'RoadType', 'LargeVehicles', 'Landmarks', 'Weather']
for col in cat_cols:
    df[col] = df[col].fillna('Unknown').astype(str)

temp_median = df['Temperature'].median()
df['Temperature'] = df['Temperature'].fillna(temp_median)

FEATURE_COLS = [c for c in df.columns if c not in ['demand', 'day']]
print(f"Features ({len(FEATURE_COLS)}): {FEATURE_COLS}")

X, y = df[FEATURE_COLS], df['demand']

tscv = TimeSeriesSplit(n_splits=5)

cb_scores, lgbm_scores = [], []
cb_models, lgbm_models = [], []
last_cb_oof = last_lgbm_oof = last_y_val = None

for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
    X_tr,  X_val = X.iloc[train_idx],  X.iloc[val_idx]
    y_tr,  y_val = y.iloc[train_idx],  y.iloc[val_idx]

    # ── CatBoost ──
    cb = CatBoostRegressor(
        iterations=2000, learning_rate=0.03, depth=8, l2_leaf_reg=5,
        cat_features=cat_cols, eval_metric='R2', random_seed=42,
        verbose=200, early_stopping_rounds=50
    )
    cb.fit(X_tr, y_tr, eval_set=(X_val, y_val), use_best_model=True)
    cb_preds = cb.predict(X_val)
    cb_r2    = max(0, r2_score(y_val, cb_preds)) * 100
    cb_scores.append(cb_r2)
    cb_models.append(cb)

    # ── LightGBM ──
    X_tr_lgbm  = X_tr.copy()
    X_val_lgbm = X_val.copy()
    for col in cat_cols:
        X_tr_lgbm[col]  = X_tr_lgbm[col].astype('category')
        X_val_lgbm[col] = X_val_lgbm[col].astype('category')

    lgbm = LGBMRegressor(
        n_estimators=2000, learning_rate=0.03, num_leaves=127,
        min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=1.0, random_state=42
    )
    lgbm.fit(
        X_tr_lgbm, y_tr,
        eval_set=[(X_val_lgbm, y_val)],
        eval_metric='r2',
        callbacks=[early_stopping(50, verbose=False), log_evaluation(200)]
    )
    lgbm_preds = lgbm.predict(X_val_lgbm)
    lgbm_r2    = max(0, r2_score(y_val, lgbm_preds)) * 100
    lgbm_scores.append(lgbm_r2)
    lgbm_models.append(lgbm)

    print(f"Fold {fold+1} | CB R²: {cb_r2:.2f} | LGBM R²: {lgbm_r2:.2f}")
    last_cb_oof, last_lgbm_oof, last_y_val = cb_preds, lgbm_preds, y_val

print(f"\nMean CV — CatBoost: {np.mean(cb_scores):.2f} | LGBM: {np.mean(lgbm_scores):.2f}")

def neg_r2_blend(w):
    blended = w * last_cb_oof + (1 - w) * last_lgbm_oof
    return -(max(0, r2_score(last_y_val, blended)) * 100)

result = minimize_scalar(neg_r2_blend, bounds=(0, 1), method='bounded')
best_w = result.x
print(f"Optimal blend — CB: {best_w:.3f} | LGBM: {1-best_w:.3f}")
print(f"Blended R² last fold: {-result.fun:.2f}")

best_cb_iters   = int(np.mean([m.get_best_iteration() for m in cb_models]))
best_lgbm_iters = int(np.mean([m.best_iteration_ for m in lgbm_models]))
print(f"Final iters — CB: {best_cb_iters} | LGBM: {best_lgbm_iters}")

final_cb = CatBoostRegressor(
    iterations=best_cb_iters, learning_rate=0.03, depth=8, l2_leaf_reg=5,
    cat_features=cat_cols, random_seed=42, verbose=200
)
final_cb.fit(X, y)

X_lgbm = X.copy()
for col in cat_cols:
    X_lgbm[col] = X_lgbm[col].astype('category')

final_lgbm = LGBMRegressor(
    n_estimators=best_lgbm_iters, learning_rate=0.03, num_leaves=127,
    min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
    reg_alpha=0.1, reg_lambda=1.0, random_state=42, verbose=100
)
final_lgbm.fit(X_lgbm, y)

test_raw = pd.read_csv('dataset/test.csv')

test_df = engineer_features(test_raw)      
test_df['is_Temp_missing']     = test_df['Temperature'].isna().astype(int)
test_df['is_Weather_missing']  = test_df['Weather'].isna().astype(int)
test_df['is_RoadType_missing'] = test_df['RoadType'].isna().astype(int)
test_df['Temperature']         = test_df['Temperature'].fillna(temp_median)
test_df['is_test']             = 1
test_df['demand']              = np.nan


test_df = test_df.merge(latlon_df, on='geohash', how='left')
missing_mask = test_df['lat'].isna()
if missing_mask.any():
    unseen = test_df.loc[missing_mask, 'geohash'].unique()
    print(f"Decoding {len(unseen)} unseen geohashes...")
    for gh in unseen:
        lat, lon = decode_geohash(gh)
        test_df.loc[test_df['geohash'] == gh, 'lat'] = lat
        test_df.loc[test_df['geohash'] == gh, 'lon'] = lon

test_df['geohash_macro_4'] = test_df['geohash'].str[:4]
test_df['geohash_macro_5'] = test_df['geohash'].str[:5]
for col in cat_cols:
    test_df[col] = test_df[col].fillna('Unknown').astype(str)


train_history            = df[['geohash', 'day', 'Hour', 'Minute', 'demand']].copy()
train_history['is_test'] = 0
train_history['Index']   = -1          # dummy index for train rows

static_cols = [
    'Index', 'geohash', 'day', 'Hour', 'Minute', 'demand', 'is_test',
    'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks',
    'Temperature', 'Weather',
    'Hour_sin', 'Hour_cos', 'Minute_sin', 'Minute_cos',
    'day_of_week', 'is_weekend', 'is_morning_rush', 'is_evening_rush',
    'is_Temp_missing', 'is_Weather_missing', 'is_RoadType_missing',
    'lat', 'lon', 'geohash_macro_4', 'geohash_macro_5'
]

combined = pd.concat(
    [train_history,
     test_df[[c for c in static_cols if c in test_df.columns]]],
    ignore_index=True
)
combined = combined.sort_values(['geohash', 'day', 'Hour', 'Minute']).reset_index(drop=True)


lag_roll_cols = (
    [f'demand_lag_{lag}' for lag in LAG_COLS] +
    [f'rolling_mean_{win}' for win in ROLL_WINDOWS] +
    [f'rolling_std_{win}'  for win in ROLL_WINDOWS] +
    ['geo_hour_hist_mean']
)
for col in lag_roll_cols:
    combined[col] = np.nan


numeric_medians = {
    col: df[col].median()
    for col in FEATURE_COLS
    if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
}

print(f"Combined shape: {combined.shape} | Test rows: {(combined['is_test']==1).sum()}")


all_geohashes = combined['geohash'].unique()
print(f"\nForecasting across {len(all_geohashes)} geohashes...")

for gh_num, gh in enumerate(all_geohashes):
    if gh_num % 100 == 0:
        print(f"  Geohash {gh_num}/{len(all_geohashes)}")

    gh_mask = combined['geohash'] == gh
    gh_idx  = combined.index[gh_mask].tolist()   

    if not combined.loc[gh_idx, 'is_test'].any():
        continue


    for pos, idx in enumerate(gh_idx):
        is_test_row = combined.at[idx, 'is_test'] == 1


        geo_mean = global_hour_mean.get(combined.at[idx, 'Hour'], global_demand_mean)
        combined.at[idx, 'geo_hour_hist_mean'] = geo_mean


        for lag in LAG_COLS:
            lag_pos = pos - lag
            if lag_pos >= 0:
                val = combined.at[gh_idx[lag_pos], 'demand']
                combined.at[idx, f'demand_lag_{lag}'] = val if not pd.isna(val) else geo_mean
            else:
                combined.at[idx, f'demand_lag_{lag}'] = geo_mean


        for win in ROLL_WINDOWS:
            past = [
                combined.at[gh_idx[pos - k], 'demand']
                for k in range(1, min(win + 1, pos + 1))
                if not pd.isna(combined.at[gh_idx[pos - k], 'demand'])
            ]
            combined.at[idx, f'rolling_mean_{win}'] = np.mean(past) if past else geo_mean
            combined.at[idx, f'rolling_std_{win}']  = np.std(past)  if len(past) > 1 else 0.0


        if not is_test_row:
            continue


        row = combined.loc[[idx], FEATURE_COLS].copy()
        for col in cat_cols:
            row[col] = row[col].fillna('Unknown').astype(str)


        for col in FEATURE_COLS:
            if row[col].isna().any():
                row[col] = row[col].fillna(numeric_medians.get(col, 0.0))

        row_lgbm = row.copy()
        for col in cat_cols:
            row_lgbm[col] = row_lgbm[col].astype('category')

        pred_cb   = final_cb.predict(row)[0]
        pred_lgbm = final_lgbm.predict(row_lgbm)[0]
        combined.at[idx, 'demand'] = max(0.0, best_w * pred_cb + (1 - best_w) * pred_lgbm)


test_rows    = combined[combined['is_test'] == 1][FEATURE_COLS]
nan_frac     = test_rows.isna().mean()
problem_cols = nan_frac[nan_frac > 0].sort_values(ascending=False)
if len(problem_cols) > 0:
    print("\n⚠ WARNING — NaN features remaining:")
    print(problem_cols.head(15))
else:
    print("\n✓ No NaN features — good to go")



final_test = combined[combined['is_test'] == 1][['Index', 'demand']].copy()
final_test['demand'] = final_test['demand'].clip(lower=0)
final_test = final_test.sort_values('Index').reset_index(drop=True)
final_test.to_csv('submission.csv', index=False)

print(f"\nDone.")
print(f"Rows       : {len(final_test)}")
print(f"Mean demand: {final_test['demand'].mean():.4f}")
print(f"Min  demand: {final_test['demand'].min():.4f}")
print(f"Max  demand: {final_test['demand'].max():.4f}")

# Features (41): ['geohash', 'RoadType', 'NumberofLanes', 'LargeVehicles', 'Landmarks', 'Temperature', 'Weather', 'Hour', 'Minute', 'Hour_sin', 'Hour_cos', 'Minute_sin', 'Minute_cos', 'day_of_week', 'is_weekend', 'is_morning_rush', 'is_evening_rush', 'is_Temp_missing', 'is_Weather_missing', 'is_RoadType_missing', 'demand_lag_1', 'demand_lag_2', 'demand_lag_3', 'demand_lag_4', 'demand_lag_8', 'demand_lag_12', 'demand_lag_48', 'demand_lag_96', 'rolling_mean_3', 'rolling_std_3', 'rolling_mean_6', 'rolling_std_6', 'rolling_mean_12', 'rolling_std_12', 'rolling_mean_24', 'rolling_std_24', 'geo_hour_hist_mean', 'lat', 'lon', 'geohash_macro_4', 'geohash_macro_5']
