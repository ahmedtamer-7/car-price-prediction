# Used Car Price Valuation System

End-to-end machine learning valuation pipeline and Streamlit web application for predicting used vehicle market prices from Craigslist listing data.

## Model Benchmark

All models were trained and evaluated on the same stratified preprocessing pipeline (`99,831` cleaned records after removing `169` zero-odometer anomalies; 80/20 train-test split: `79,864` train / `19,967` test).

| Model | Train R2 | Test R2 | Test MAE | Test RMSE |
| :--- | :---: | :---: | :---: | :---: |
| LinearRegression (Baseline) | 0.7133 | 0.7093 | $4,663 | $6,576 |
| LGBMRegressor | 0.8325 | 0.8214 | $3,338 | $5,155 |
| RandomForestRegressor | 0.8889 | 0.8296 | $3,169 | $5,035 |
| XGBRegressor (Default) | 0.8639 | 0.8313 | $3,226 | $5,011 |
| ExtraTreesRegressor | 0.8989 | 0.8387 | $3,068 | $4,899 |
| **Tuned XGBRegressor (5-Fold CV)** | **0.9099** | **0.8567** | **$2,895** | **$4,618** |

- **5-Fold Cross-Validation RMSE:** `$4,646` (within `$28` of Test RMSE, confirming generalization stability without data leakage).
- **Serialized Model Size:** `1.95 MB` (`artifacts/xgb_car_price_pipeline.joblib`, `compress=3`).
- **Training-Serving Parity:** Verified exact match (`$7,662.11`) between notebook evaluation and `model.predict.inference`.
- **Production Safeguards:** Enforces a `$500` market floor (`min_price` from training distribution) to eliminate negative edge-case predictions, fixed `reference_year = 2026` to prevent temporal feature drift, and zero-age clipping (`clip(lower=1)`) in `miles_per_year`.

## Project Architecture

```text
car-price-prediction/
├── .streamlit/
│   └── config.toml                 # Dark theme configuration
├── NoteBooks/
│   └── Car_Price_Prediction.ipynb  # EDA, model benchmarking, 5-fold CV tuning, export
├── artifacts/
│   ├── xgb_car_price_pipeline.joblib
│   └── metadata.json               # Allowed categories, reference year, price floor
├── assets/cars/                    # Local showcase imagery
├── model/
│   ├── __init__.py
│   ├── preprocess.py               # Input validation and deterministic feature engineering
│   └── predict.py                  # Cached model loading and inference interface
├── app.py                          # Decoupled Streamlit UI
└── requirements.txt