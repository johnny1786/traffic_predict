# Traffic Demand Prediction - Competition Report

## Final decision

Promoted final submission:

- `submission.csv`
- `outputs/submission.csv`

Model: raw panel `ExtraTreesRegressor`, chosen by day-49 continuation validation.

Backup proven leaderboard file:

- `outputs/submission_proven_9078397.csv`

Known score for backup: **90.78397**.

## Dataset forensics

- Train: `77299 x 11`
- Test: `41778 x 10`
- Train days: full day `48` plus day `49` slots `0` through `8` (`0:00` to `2:00`)
- Test: day `49` slots `9` through `55` (`2:15` to `13:45`)
- All geohashes are length `6` and share prefix `qp0`
- Decoded coordinate range:
  - latitude: `-5.4849` to `-5.2377`
  - longitude: `90.5878` to `90.9723`
- Train geohashes: `1249`
- Test geohashes: `1190`
- Shared geohashes: `1180`
- Test-only cold starts: `10`
- Exact duplicate observed feature rows in train: `0`

Panel completeness is partial, not rectangular:

- Day 48 geohash slot count: mean `55.94`, max `96`
- Day 49 known geohash slot count: mean `7.30`, max `9`
- Test geohash slot count: mean `35.11`, max `47`

## Variance decomposition

In-sample group-mean R2:

- `RoadType`: **74.85**
- `geohash`: **69.43**
- `NumberOfLanes`: **31.68**
- `slot`: **1.78**
- `RoadType + NumberOfLanes`: **75.16**
- `geohash + RoadType`: **88.44**
- `geohash + hour`: **94.82**
- `geohash + slot`: **97.54**

Interpretation:

- The strongest single signal is `RoadType`, followed closely by geohash identity.
- The strongest structural signal is the geohash-time panel.
- In-sample near-100 is easy with geohash-slot means, but this is not proof of test near-100 because day-49 continuation differs from day 48.

## Day 48 to day 49 relationship

Validation on known day-49 rows:

- Previous-day same `geohash + slot`: **48.34**
- Day-48 geohash mean: **65.59**

The public-best submission is highly correlated with day-48 same geohash-slot values:

- correlation: about **0.942**
- mean absolute difference: about **0.0387**
- coverage: about **88.9%**

This explains why the current approach works: it exploits panel structure, but it also learns corrections from contextual features.

## Notebook audit

`solution.ipynb` uses:

- timestamp parsing into hour/minute/time slot,
- binary encodings for large vehicles and landmarks,
- label encoding for road type/weather,
- geohash target encodings,
- geohash-hour and geohash-slot target encodings,
- decoded geohash latitude/longitude,
- LightGBM and XGBoost blend,
- log1p target transformation.

Main weaknesses:

- random KFold validation leaks panel/time structure and is optimistic,
- target encodings are partly in-sample unless carefully rebuilt OOF,
- test is a continuation of day 49, so random row validation is not the right leaderboard proxy,
- LightGBM/XGBoost could not be rerun locally because `libomp.dylib` is missing.

Why it scores **90.78397**:

- It captures the dominant `RoadType`, geohash identity, and geohash-time panel signals.
- It uses target encodings that approximate geohash-slot historical demand.
- It blends two boosted tree models, which smooths unstable rows.

## Experimental validation

Validation splits tested:

- Random row split:
  - HGB: **92.84**
  - ExtraTrees: **95.47**
- Day-49 continuation, slots `7-8`:
  - HGB: **90.42**
  - raw ExtraTrees quick probe: **93.59**
- Day-49 continuation, slots `5-8`:
  - HGB: **88.67**
  - ExtraTrees: **91.86**
- Day-48 final four hours:
  - HGB: **69.34**
  - ExtraTrees: **78.54**
- Geohash holdout:
  - HGB: **70.88**
  - ExtraTrees: **75.00**

The validation pattern says:

- random row validation is inflated,
- spatial cold-start is hard but affects only a small number of test rows,
- continuation validation supports a score above the current `90.78`,
- near-100 is not supported without leakage or a hidden deterministic test rule.

## Model search results

Blocked locally:

- LightGBM: missing `libomp.dylib`
- XGBoost: missing `libomp.dylib`

Ran successfully:

- CatBoost raw: **78.37** on conservative engineered-feature continuation split
- CatBoost log: **78.17**
- HistGradientBoosting log: **73.18**
- Raw panel ExtraTrees:
  - `raw_et300_l1`: **93.21**
  - `raw_et300_l2`: **93.43**

Best model:

- `raw_et300_l2`
- `n_estimators=300`
- `min_samples_leaf=2`
- `max_features=0.9`
- direct label-encoded geohash, geohash-slot, geohash-hour, road/slot interactions, coordinates, and Fourier time features.

## Feature ranking

Highest impact:

- `geohash + slot` direct panel key
- `geohash + hour`
- `RoadType`
- `RoadType + NumberOfLanes`
- geohash identity

Medium impact:

- decoded lat/lon
- geohash prefix hierarchy
- Fourier slot features
- weather and temperature interactions
- early day-49 calibration

Lower or risky:

- heavy smoothed target encodings for ExtraTrees: validation dropped to about **83**
- same-slot previous-day copy: only **48.34** on known day-49 rows
- pure spatial interpolation: needed for cold starts, but cold starts are few

## Upper bound analysis

Evidence for high ceiling:

- `geohash + slot` explains **97.54** in-sample.
- Random-row ExtraTrees reaches **95.47**.
- Day-49 continuation ExtraTrees reaches **93.43**.

Evidence against true near-100:

- no exact duplicate feature rows,
- day-48 same-slot transfer is only **48.34** on known day-49 rows,
- day-48 late-hour validation is much lower,
- geohash holdout is only about **75**,
- test has 10 cold-start geohashes.

Conclusion:

- A score approaching 100 is not supported by the available evidence without leakage.
- Highest realistic score range from the local evidence: **92-95**.
- Current public score **90.78397** is strong but likely not the ceiling.
- Promoted submission is expected to be a plausible improvement candidate, not a guaranteed improvement.

## Files

- Final submission: `submission.csv`
- Backup proven submission: `outputs/submission_proven_9078397.csv`
- Raw panel challenger: `outputs/submission_raw_panel_et.csv`
- Model pipeline script: `experiments.py`
- Notebook: `best_solution.ipynb`
- Logs:
  - `outputs/raw_panel_et_log.json`
  - `outputs/forensic_metrics.json`
  - `outputs/tree_fast_log.json`
