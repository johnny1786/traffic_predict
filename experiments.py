import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pygeohash as pgh
from sklearn.metrics import r2_score
from sklearn.preprocessing import LabelEncoder


DATA_DIR = "dataset"
OUT_DIR = "outputs"
os.makedirs(OUT_DIR, exist_ok=True)


def comp_score(y, p):
    return 100.0 * r2_score(y, np.clip(p, 0, 1.2))


def add_basic(df):
    df = df.copy()
    t = df["timestamp"].str.split(":", expand=True).astype(int)
    df["hour"] = t[0]
    df["minute"] = t[1]
    df["slot"] = df["hour"] * 4 + df["minute"] // 15
    df["tod"] = df["hour"] + df["minute"] / 60.0
    df["is_rush"] = (((df["hour"] >= 7) & (df["hour"] <= 10)) | ((df["hour"] >= 17) & (df["hour"] <= 20))).astype(int)
    df["is_night"] = ((df["hour"] >= 22) | (df["hour"] <= 6)).astype(int)
    for k in [1, 2, 3, 4]:
        df[f"slot_sin{k}"] = np.sin(2 * np.pi * k * df["slot"] / 96)
        df[f"slot_cos{k}"] = np.cos(2 * np.pi * k * df["slot"] / 96)
    for c in ["RoadType", "Weather"]:
        df[c] = df[c].fillna("Missing")
    df["LargeVehicles"] = df["LargeVehicles"].fillna("Missing")
    df["Landmarks"] = df["Landmarks"].fillna("Missing")
    df["Temperature"] = df["Temperature"].fillna(df["Temperature"].median())
    df["temp_missing"] = df["Temperature"].isna().astype(int)
    df["geo5"] = df["geohash"].str[:5]
    df["geo4"] = df["geohash"].str[:4]
    df["geo3"] = df["geohash"].str[:3]
    coords = df["geohash"].map(lambda g: pgh.decode(g))
    df["lat"] = [x[0] for x in coords]
    df["lon"] = [x[1] for x in coords]
    df["lat_lon"] = df["lat"] * df["lon"]
    df["lanes_road_s"] = df["NumberofLanes"].astype(str) + "_" + df["RoadType"].astype(str)
    df["slot_road"] = df["slot"].astype(str) + "_" + df["RoadType"].astype(str)
    df["slot_weather"] = df["slot"].astype(str) + "_" + df["Weather"].astype(str)
    df["geo_slot"] = df["geohash"].astype(str) + "_" + df["slot"].astype(str)
    df["geo_hour"] = df["geohash"].astype(str) + "_" + df["hour"].astype(str)
    df["geo_road"] = df["geohash"].astype(str) + "_" + df["RoadType"].astype(str)
    df["geo_weather"] = df["geohash"].astype(str) + "_" + df["Weather"].astype(str)
    df["geo5_slot"] = df["geo5"].astype(str) + "_" + df["slot"].astype(str)
    df["geo4_slot"] = df["geo4"].astype(str) + "_" + df["slot"].astype(str)
    df["road_lanes"] = df["RoadType"].astype(str) + "_" + df["NumberofLanes"].astype(str)
    df["road_lanes_slot"] = df["road_lanes"].astype(str) + "_" + df["slot"].astype(str)
    return df


def smooth_mean(train, key, target="demand", alpha=10.0):
    g = train.groupby(key)[target].agg(["mean", "count"])
    prior = train[target].mean()
    return (g["mean"] * g["count"] + prior * alpha) / (g["count"] + alpha)


def add_target_maps(fit, apply, keys, prefix, alpha=10.0):
    prior = fit["demand"].mean()
    for key in keys:
        name = f"te_{prefix}_{'_'.join(key) if isinstance(key, list) else key}"
        mp = smooth_mean(fit, key, alpha=alpha)
        apply[name] = apply.set_index(key).index.map(mp) if isinstance(key, list) else apply[key].map(mp)
        apply[name] = pd.Series(apply[name], index=apply.index).astype(float).fillna(prior)
    return apply


def add_panel_features(fit, apply):
    apply = apply.copy()
    d48 = fit[fit["day"] == 48]
    prior = fit["demand"].mean()
    for stat in ["mean", "max", "std", "median"]:
        mp = d48.groupby("geohash")["demand"].agg(stat)
        apply[f"d48_geo_{stat}"] = apply["geohash"].map(mp).fillna(prior if stat != "std" else 0)
    mp = d48.groupby(["geohash", "slot"])["demand"].mean()
    apply["d48_geo_slot"] = pd.Series(apply.set_index(["geohash", "slot"]).index.map(mp), index=apply.index).astype(float).fillna(prior)
    mp = d48.groupby(["geohash", "hour"])["demand"].mean()
    apply["d48_geo_hour"] = pd.Series(apply.set_index(["geohash", "hour"]).index.map(mp), index=apply.index).astype(float).fillna(prior)
    mp = d48.groupby(["geo5", "slot"])["demand"].mean()
    apply["d48_geo5_slot"] = pd.Series(apply.set_index(["geo5", "slot"]).index.map(mp), index=apply.index).astype(float).fillna(prior)
    mp = d48.groupby(["geo4", "slot"])["demand"].mean()
    apply["d48_geo4_slot"] = pd.Series(apply.set_index(["geo4", "slot"]).index.map(mp), index=apply.index).astype(float).fillna(prior)

    d49 = fit[fit["day"] == 49]
    if len(d49):
        early_geo = d49.groupby("geohash")["demand"].agg(["mean", "last", "max", "min"])
        for c in early_geo.columns:
            apply[f"d49_geo_early_{c}"] = apply["geohash"].map(early_geo[c]).fillna(prior)
        early48 = d48[d48["slot"].isin(d49["slot"].unique())].groupby("geohash")["demand"].mean()
        ratio = early_geo["mean"] / early48.replace(0, np.nan)
        shift = early_geo["mean"] - early48
        apply["d49_d48_geo_ratio"] = apply["geohash"].map(ratio).replace([np.inf, -np.inf], np.nan).fillna(1.0)
        apply["d49_d48_geo_shift"] = apply["geohash"].map(shift).fillna(0.0)
        apply["cal_d48_geo_slot_mul"] = apply["d48_geo_slot"] * apply["d49_d48_geo_ratio"]
        apply["cal_d48_geo_slot_add"] = apply["d48_geo_slot"] + apply["d49_d48_geo_shift"]
    else:
        for c in ["mean", "last", "max", "min"]:
            apply[f"d49_geo_early_{c}"] = prior
        apply["d49_d48_geo_ratio"] = 1.0
        apply["d49_d48_geo_shift"] = 0.0
        apply["cal_d48_geo_slot_mul"] = apply["d48_geo_slot"]
        apply["cal_d48_geo_slot_add"] = apply["d48_geo_slot"]
    return apply


def prepare(fit_raw, apply_raw):
    fit = add_basic(fit_raw)
    app = add_basic(apply_raw)
    keys = [
        "geohash", "geo5", "geo4", "geo3", "slot", "hour", "RoadType", "Weather",
        "LargeVehicles", "Landmarks", "road_lanes", "lanes_road_s", "slot_road",
        "slot_weather", "geo_slot", "geo_hour", "geo_road", "geo_weather",
        "geo5_slot", "geo4_slot", "road_lanes_slot",
    ]
    app = add_target_maps(fit, app, keys, "full", alpha=8.0)
    app = add_panel_features(fit, app)
    return fit, app


def encode_frames(train_feat, valid_feat, test_feat=None):
    cat_cols = [
        "geohash", "RoadType", "LargeVehicles", "Landmarks", "Weather",
        "geo5", "geo4", "geo3", "lanes_road_s", "slot_road", "slot_weather",
        "geo_slot", "geo_hour", "geo_road", "geo_weather", "geo5_slot",
        "geo4_slot", "road_lanes", "road_lanes_slot",
    ]
    frames = [train_feat, valid_feat] + ([] if test_feat is None else [test_feat])
    for col in cat_cols:
        le = LabelEncoder()
        vals = pd.concat([f[col].astype(str) for f in frames], axis=0)
        le.fit(vals)
        for f in frames:
            f[f"le_{col}"] = le.transform(f[col].astype(str))
    drop = {"demand", "timestamp", "Index"}
    feature_cols = [c for c in train_feat.columns if c not in drop and train_feat[c].dtype != "object"]
    return feature_cols


@dataclass
class Result:
    name: str
    score: float
    preds: np.ndarray
    test_preds: np.ndarray = None


def train_lgb(X_tr, y_tr, X_va, y_va, X_te=None, seed=42, log=False, params=None):
    import lightgbm as lgb

    yy = np.log1p(y_tr) if log else y_tr
    y_eval = np.log1p(y_va) if log else y_va
    base = dict(
        n_estimators=3000, learning_rate=0.025, num_leaves=127, max_depth=-1,
        min_child_samples=12, subsample=0.85, colsample_bytree=0.85,
        reg_alpha=0.02, reg_lambda=0.05, random_state=seed, n_jobs=-1,
        objective="regression",
    )
    if params:
        base.update(params)
    m = lgb.LGBMRegressor(**base)
    m.fit(X_tr, yy, eval_set=[(X_va, y_eval)], callbacks=[lgb.early_stopping(150, verbose=False)])
    pv = m.predict(X_va, num_iteration=m.best_iteration_)
    pt = m.predict(X_te, num_iteration=m.best_iteration_) if X_te is not None else None
    if log:
        pv, pt = np.expm1(pv), (np.expm1(pt) if pt is not None else None)
    return m, np.clip(pv, 0, 1.2), None if pt is None else np.clip(pt, 0, 1.2)


def train_xgb(X_tr, y_tr, X_va, y_va, X_te=None, seed=42, log=False, params=None):
    from xgboost import XGBRegressor

    yy = np.log1p(y_tr) if log else y_tr
    y_eval = np.log1p(y_va) if log else y_va
    base = dict(
        n_estimators=2500, learning_rate=0.025, max_depth=7, min_child_weight=3,
        subsample=0.85, colsample_bytree=0.85, reg_alpha=0.02, reg_lambda=0.08,
        random_state=seed, n_jobs=-1, objective="reg:squarederror",
        early_stopping_rounds=120, eval_metric="rmse",
    )
    if params:
        base.update(params)
    m = XGBRegressor(**base)
    m.fit(X_tr, yy, eval_set=[(X_va, y_eval)], verbose=False)
    pv = m.predict(X_va)
    pt = m.predict(X_te) if X_te is not None else None
    if log:
        pv, pt = np.expm1(pv), (np.expm1(pt) if pt is not None else None)
    return m, np.clip(pv, 0, 1.2), None if pt is None else np.clip(pt, 0, 1.2)


def train_cat(X_tr, y_tr, X_va, y_va, X_te=None, seed=42, log=False):
    from catboost import CatBoostRegressor

    yy = np.log1p(y_tr) if log else y_tr
    m = CatBoostRegressor(
        iterations=3500, learning_rate=0.025, depth=8, loss_function="RMSE",
        random_seed=seed, l2_leaf_reg=4.0, subsample=0.85, rsm=0.85,
        od_type="Iter", od_wait=150, verbose=False,
    )
    m.fit(X_tr, yy, eval_set=(X_va, np.log1p(y_va) if log else y_va), use_best_model=True)
    pv = m.predict(X_va)
    pt = m.predict(X_te) if X_te is not None else None
    if log:
        pv, pt = np.expm1(pv), (np.expm1(pt) if pt is not None else None)
    return m, np.clip(pv, 0, 1.2), None if pt is None else np.clip(pt, 0, 1.2)


def train_hgb(X_tr, y_tr, X_va, y_va, X_te=None, seed=42, log=False, params=None):
    from sklearn.ensemble import HistGradientBoostingRegressor

    yy = np.log1p(y_tr) if log else y_tr
    base = dict(
        max_iter=900, learning_rate=0.035, max_leaf_nodes=63,
        l2_regularization=0.03, min_samples_leaf=12, random_state=seed,
        early_stopping=True, validation_fraction=0.12, n_iter_no_change=80,
    )
    if params:
        base.update(params)
    m = HistGradientBoostingRegressor(**base)
    m.fit(X_tr, yy)
    pv = m.predict(X_va)
    pt = m.predict(X_te) if X_te is not None else None
    if log:
        pv, pt = np.expm1(pv), (np.expm1(pt) if pt is not None else None)
    return m, np.clip(pv, 0, 1.2), None if pt is None else np.clip(pt, 0, 1.2)


def run_holdout():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    all_basic = add_basic(train)
    valid_mask = (all_basic["day"] == 49) & (all_basic["slot"].isin([7, 8]))
    fit_raw = train.loc[~valid_mask].reset_index(drop=True)
    valid_raw = train.loc[valid_mask].reset_index(drop=True)
    fit_feat, tr_feat = prepare(fit_raw, fit_raw)
    _, va_feat = prepare(fit_raw, valid_raw)
    _, te_feat = prepare(fit_raw, test)
    feature_cols = encode_frames(tr_feat, va_feat, te_feat)
    X_tr, y_tr = tr_feat[feature_cols].fillna(0), fit_raw["demand"].values
    X_va, y_va = va_feat[feature_cols].fillna(0), valid_raw["demand"].values
    X_te = te_feat[feature_cols].fillna(0)

    results = []
    configs = [
        ("lgb_raw_a", train_lgb, False, 42, None),
        ("lgb_log_a", train_lgb, True, 43, None),
        ("lgb_raw_deep", train_lgb, False, 44, dict(num_leaves=255, learning_rate=0.018, min_child_samples=8, colsample_bytree=0.75)),
        ("xgb_raw_a", train_xgb, False, 45, None),
        ("xgb_log_a", train_xgb, True, 46, None),
        ("hgb_raw_a", train_hgb, False, 49, None),
        ("hgb_log_a", train_hgb, True, 50, None),
        ("cat_raw_a", train_cat, False, 47, None),
        ("cat_log_a", train_cat, True, 48, None),
    ]
    for name, fn, log, seed, params in configs:
        try:
            if fn is train_cat:
                _, pv, pt = fn(X_tr, y_tr, X_va, y_va, X_te, seed=seed, log=log)
            else:
                _, pv, pt = fn(X_tr, y_tr, X_va, y_va, X_te, seed=seed, log=log, params=params)
        except Exception as e:
            print(name, "SKIPPED", repr(e))
            continue
        sc = comp_score(y_va, pv)
        print(name, sc)
        results.append(Result(name, sc, pv, pt))

    # Coarse non-negative ensemble weight search on holdout.
    P = np.vstack([r.preds for r in results]).T
    best = (-1, None)
    rng = np.random.default_rng(2026)
    candidates = [np.eye(len(results))[i] for i in range(len(results))]
    candidates += [rng.dirichlet(np.ones(len(results))) for _ in range(2500)]
    for w in candidates:
        sc = comp_score(y_va, P @ w)
        if sc > best[0]:
            best = (sc, w)
    print("ensemble", best[0], dict(zip([r.name for r in results], best[1].round(4))))
    log = {
        "valid_rows": int(len(y_va)),
        "features": feature_cols,
        "scores": {r.name: r.score for r in results},
        "ensemble_score": best[0],
        "weights": dict(zip([r.name for r in results], map(float, best[1]))),
    }
    with open(os.path.join(OUT_DIR, "experiment_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    return log


def train_final():
    train = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    _, tr_feat = prepare(train, train)
    _, te_feat = prepare(train, test)
    feature_cols = encode_frames(tr_feat, te_feat)
    X, y = tr_feat[feature_cols].fillna(0), train["demand"].values
    Xt = te_feat[feature_cols].fillna(0)

    # Final weights come from the holdout log when present.
    weights = {
        "lgb_raw_a": 0.20,
        "lgb_log_a": 0.10,
        "lgb_raw_deep": 0.30,
        "xgb_raw_a": 0.15,
        "xgb_log_a": 0.05,
        "hgb_raw_a": 0.05,
        "hgb_log_a": 0.05,
        "cat_raw_a": 0.15,
        "cat_log_a": 0.05,
    }
    log_path = os.path.join(OUT_DIR, "experiment_log.json")
    if os.path.exists(log_path):
        weights.update(json.load(open(log_path))["weights"])

    hold_n = max(3000, int(0.08 * len(X)))
    X_tr, X_va = X.iloc[:-hold_n], X.iloc[-hold_n:]
    y_tr, y_va = y[:-hold_n], y[-hold_n:]
    preds = {}
    configs = [
        ("lgb_raw_a", train_lgb, False, 52, None),
        ("lgb_log_a", train_lgb, True, 53, None),
        ("lgb_raw_deep", train_lgb, False, 54, dict(num_leaves=255, learning_rate=0.018, min_child_samples=8, colsample_bytree=0.75)),
        ("xgb_raw_a", train_xgb, False, 55, None),
        ("xgb_log_a", train_xgb, True, 56, None),
        ("hgb_raw_a", train_hgb, False, 59, None),
        ("hgb_log_a", train_hgb, True, 60, None),
        ("cat_raw_a", train_cat, False, 57, None),
        ("cat_log_a", train_cat, True, 58, None),
    ]
    for name, fn, log, seed, params in configs:
        try:
            if fn is train_cat:
                _, _, pt = fn(X_tr, y_tr, X_va, y_va, Xt, seed=seed, log=log)
            else:
                _, _, pt = fn(X_tr, y_tr, X_va, y_va, Xt, seed=seed, log=log, params=params)
        except Exception as e:
            print(name, "SKIPPED", repr(e))
            continue
        preds[name] = pt
        pd.DataFrame({"Index": test["Index"], "demand": pt}).to_csv(os.path.join(OUT_DIR, f"submission_{name}.csv"), index=False)
    wsum = sum(weights.get(k, 0) for k in preds)
    final = sum(preds[k] * weights.get(k, 0) for k in preds) / wsum
    final = np.clip(final, 0, 1)
    sub = pd.DataFrame({"Index": test["Index"], "demand": final})
    sub.to_csv(os.path.join(OUT_DIR, "submission.csv"), index=False)
    print("final saved", sub.shape, sub["demand"].describe().to_dict())


if __name__ == "__main__":
    run_holdout()
    train_final()
