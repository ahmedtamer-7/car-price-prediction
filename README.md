# Used Car Price Valuation System

End-to-end machine learning valuation pipeline and Streamlit web application for estimating used vehicle market prices from Craigslist listing data. The system decouples deterministic preprocessing and inference (`model/`) from the presentation layer (`app.py`) and serves a single serialized `scikit-learn` / `XGBoost` pipeline with verified training-serving parity.

## Live Demo

**[Used Car Price Valuation System – Streamlit Cloud](https://car-price-prediction-route-final-project.streamlit.app/)**

Enter vehicle specifications or select a market benchmark to obtain an instant estimated market valuation and an expected price range based on test MAE. Predictions represent statistical estimates derived from historical listing data rather than guaranteed transaction prices.

## Project Overview

The valuation pipeline predicts the target variable `price` from 12 user-provided vehicle specifications and 2 deterministic engineered features:

- **Vehicle Identity & Specs:** `manufacturer`, `year` (converted to `car_age`), `type`, `cylinders`, `fuel`, `transmission`, `drive`, `paint_color`
- **Usage & Condition:** `odometer`, `miles_per_year` (engineered), `condition`, `title_status`
- **Market Geography:** `state`

## Dataset & Data Hygiene

- **Source:** [Craigslist Used Cars EDA – Hugging Face](https://huggingface.co/datasets/Yoad22/craigslist-used-cars-eda) (`vehicles_clean.csv`)
- **Initial Sample:** `100,000` records (`0` duplicate rows, `0` null values after categorical `"unknown"` encoding)
- **Anomaly Removal:** Removed `169` zero-odometer records (`odometer == 0`), yielding `99,831` cleaned listings
- **Split Strategy:** 80/20 train-test split (`79,864` training rows / `19,967` held-out test rows)
- **Feature Engineering:**
  - `car_age = 2026 - year` using a fixed reference year (`reference_year = 2026`) to prevent temporal feature drift
  - `miles_per_year = odometer / clip(car_age, lower=1)` to capture usage intensity while preventing division-by-zero errors on current-year vehicles

## Engineering Workflow

The notebook `NoteBooks/Car_Price_Prediction.ipynb` documents the complete experimental pipeline:

1. Data audit, schema validation, cardinality inspection, and anomaly filtering (`169` zero-odometer rows removed).
2. Deterministic feature engineering (`car_age` and `miles_per_year`).
3. Leakage-free preprocessing inside a `ColumnTransformer` (`StandardScaler` for numerical features and `OneHotEncoder` for categorical features).
4. Multi-model benchmarking across linear, bagging, and gradient-boosted regressors on identical splits.
5. Hyperparameter optimization of `XGBRegressor` using 5-fold cross-validation (`Best CV RMSE: $4,646`).
6. Diagnostic validation via Actual vs. Predicted scatter analysis, residual distribution inspection (centered at zero with no systematic bias), and gain-based feature importance analysis.
7. Export of the unified `Pipeline` (`artifacts/xgb_car_price_pipeline.joblib`, `compress=3`) and schema/range constants (`artifacts/metadata.json`).
8. Decoupled production packaging (`model/preprocess.py`, `model/predict.py`), exact training-serving parity testing, and deployment via Streamlit Community Cloud.

## Model Performance & Benchmark

All candidate models were trained on `79,864` rows and evaluated on the same held-out test set of `19,967` rows.

| Model | Train R² | Test R² | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| LinearRegression (Baseline) | 0.7133 | 0.7093 | $4,663 | $6,576 |
| LGBMRegressor | 0.8325 | 0.8214 | $3,338 | $5,155 |
| RandomForestRegressor | 0.8889 | 0.8296 | $3,169 | $5,035 |
| XGBRegressor (Default) | 0.8639 | 0.8313 | $3,226 | $5,011 |
| ExtraTreesRegressor | 0.8989 | 0.8387 | $3,068 | $4,899 |
| **Tuned XGBRegressor (5-Fold CV)** | **0.9099** | **0.8567** | **$2,895** | **$4,618** |

### Selected Champion Model

The tuned `XGBRegressor` pipeline was selected for production because it achieved the highest test R² (`0.8567`), lowest test MAE (`$2,895`), lowest test RMSE (`$4,618`), and a compact serialized artifact size (`1.95 MB`) suitable for low-latency cloud inference.

- **Tuned Hyperparameters:** `n_estimators=700`, `max_depth=8`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.85`, `min_child_weight=5`
- **5-Fold Cross-Validation RMSE:** `$4,646` (within `$28` of Test RMSE, confirming generalization stability without data leakage)
- **Top Predictive Signals (Gain Importance):** `car_age` (`0.0709`), `fuel_diesel` (`0.0566`), `cylinders` (`0.0532`), `drive_fwd` (`0.0337`), `title_status_clean` (`0.0220`)

## Production Safeguards

- **Negative Price Guard:** Enforces a `$500` market floor (`min_price` extracted from the training target distribution) inside `model/predict.py` to prevent unconstrained tree residuals from outputting negative prices on extreme edge cases.
- **Temporal Drift Prevention:** Pins `reference_year = 2026` inside `artifacts/metadata.json` so inference-time `car_age` remains aligned with the training distribution regardless of deployment year.
- **Strict Input Validation:** `model/preprocess.py` validates required columns, rejects null/non-finite/non-positive numeric values, normalizes string casing/whitespace, maps empty categories to `"unknown"`, and enforces the exact 13-feature column order.
- **Cached Stateless Inference:** `model/predict.py` caches both the pipeline and metadata via `functools.lru_cache`, remaining completely independent of Streamlit for direct reuse in REST APIs or batch scoring.
- **Verified Training-Serving Parity:** Production inference matches notebook evaluation identically (`$7,662.11`) on the held-out reference record.

## Project Architecture

```text
car-price-prediction/
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── NoteBooks/
│   └── Car_Price_Prediction.ipynb  # EDA, benchmarking, 5-fold CV tuning, export
├── artifacts/
│   ├── xgb_car_price_pipeline.joblib  # Unified preprocessing + tuned XGBoost pipeline (1.95 MB)
│   └── metadata.json                  # Allowed categories, cylinders, reference year, price floor
├── assets/
│   └── cars/                       # Local showcase imagery
├── model/
│   ├── __init__.py
│   ├── preprocess.py               # Input validation and deterministic feature engineering
│   └── predict.py                  # Cached model loader and inference entrypoint
├── app.py                          # Decoupled Streamlit UI
├── .gitignore
├── README.md
└── requirements.txt
```

## Run Locally

1. Clone the repository:

   ```bash
   git clone [https://github.com/ahmedtamer-7/car-price-prediction.git]()https://github.com/ahmedtamer-7/car-price-prediction.git
   cd car-price-prediction
   ```

2. Create and activate a virtual environment (Python `3.12+` recommended to match pinned `requirements.txt`):

   **Windows (PowerShell):**
   ```powershell
   python -m venv venv
   venv\Scripts\activate
   ```

   **Linux / macOS:**
   ```bash
   python -m venv venv
   source venv/bin/activate
   ```

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch the Streamlit application:

   ```bash
   streamlit run app.py
   ```

## Parity Verification

Run the following command from the repository root to verify exact numerical parity (`7662.11`) between the exported production package and notebook test evaluation:

```bash
python -c "from model.predict import inference; sample = {'year': 2007, 'manufacturer': 'audi', 'condition': 'unknown', 'cylinders': 4, 'fuel': 'gas', 'odometer': 118574, 'title_status': 'clean', 'transmission': 'automatic', 'drive': 'unknown', 'type': 'wagon', 'paint_color': 'grey', 'state': 'il'}; print('Parity Prediction:', inference(sample))"
```

## Notes

- The application loads the pre-trained serialized pipeline from `artifacts/xgb_car_price_pipeline.joblib` and never retrains during user requests.
- Market prices for ultra-low listings and top-end luxury trims carry higher residual variance due to Craigslist listing noise (such as dealer down-payment entries) and the absence of model/trim granularity in the source dataset.