# Traffic Demand Prediction and Analytics

An end-to-end machine learning project for forecasting traffic demand from time, location, road, vehicle, landmark, and weather information. The project combines exploratory data analysis (EDA), geospatial and temporal feature engineering, and tree-based regression to produce competition-ready demand predictions.

## Highlights

- Analysed **77,299 traffic records** to identify demand variation by time of day, road type, geography, and weather conditions.
- Engineered predictive features from timestamps, six-character geohashes, road attributes, weather, and traffic context.
- Built and evaluated regression models including **XGBoost**, Extra Trees, HistGradientBoosting, CatBoost, and LightGBM where available.
- Used a time-aware continuation split that holds out later day-49 time slots, avoiding overly optimistic random-row validation.
- Generated a submission file in the required `Index,demand` format.

## Tech Stack

Python · Pandas · NumPy · Scikit-learn · XGBoost · Matplotlib · PyGeoHash

Optional experiment dependencies: CatBoost and LightGBM.

## Dataset

| Split | Rows | Description |
| --- | ---: | --- |
| Training | 77,299 | Historical observations with the `demand` target |
| Test | 41,778 | Future traffic observations for forecasting |

Each observation includes temporal fields (`day`, `timestamp`), a `geohash` location, road characteristics, vehicle and landmark indicators, temperature, weather, and—within the training set—traffic demand.

## Workflow

1. **Exploratory data analysis**
   - Profiled missing values, demand distribution, road types, lane counts, weather, locations, and temporal coverage.
   - Examined how traffic demand changes across 15-minute time slots and geographic regions.

2. **Feature engineering**
   - Parsed timestamps into hour, minute, 15-minute slot, time-of-day, rush-hour, and nighttime indicators.
   - Added cyclical Fourier features to represent daily periodicity.
   - Decoded geohashes into latitude and longitude and generated location-prefix features.
   - Created road–lane, road–time, weather–time, geohash–hour, and geohash–slot interactions.
   - Added historical group statistics and calibration features derived strictly from the available training period.

3. **Model development and validation**
   - Trained tree-based regression models, including XGBoost, using engineered numeric and encoded categorical features.
   - Evaluated models on a chronological holdout that mirrors the task: predict later time slots from earlier observations.
   - Compared model variants and retained experiment logs for reproducibility.

4. **Prediction and submission**
   - Retrained the chosen pipeline on all available training data.
   - Generated non-negative demand predictions for the test set.
   - Saved final predictions to `submission.csv`.

## Project Structure

```text
.
├── dataset/
│   ├── train.csv                 # Training data
│   ├── test.csv                  # Test data
│   └── sample_submission.csv     # Required submission schema
├── experiments.py                # Feature engineering and model experiments
├── best_solution.ipynb           # Exploratory analysis and modelling notebook
├── outputs/
│   ├── experiment_report.md      # Validation and data-forensics summary
│   └── *.csv / *.json            # Candidate submissions and experiment logs
└── submission.csv                # Final prediction file
```

## Getting Started

1. Clone the repository and enter the project folder.

   ```bash
   git clone https://github.com/<your-username>/<your-repository>.git
   cd <your-repository>
   ```

2. Create and activate a virtual environment.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies.

   ```bash
   pip install pandas numpy scikit-learn xgboost matplotlib pygeohash
   ```

   To run the full experiment suite, also install optional model libraries:

   ```bash
   pip install catboost lightgbm
   ```

4. Place the competition files in `dataset/` as `train.csv` and `test.csv`, then run:

   ```bash
   python3 experiments.py
   ```

## Output Format

The final output follows the competition schema:

```csv
Index,demand
0,0.4821
1,0.5178
```

## Resume Summary

**Traffic Demand Prediction and Analytics** | June 2026  
*Tools: Python, Pandas, NumPy, XGBoost, Matplotlib, Scikit-Learn*

- Performed exploratory data analysis on 77K+ traffic records, identifying temporal, geographical, and weather-driven demand patterns.
- Engineered features from timestamps, geohashes, and traffic attributes to improve predictive performance and uncover actionable insights.
- Built machine learning regression models using XGBoost and feature engineering techniques for traffic demand forecasting.

