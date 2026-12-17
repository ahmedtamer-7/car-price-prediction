from functools import lru_cache
import json
from pathlib import Path

import joblib
import pandas as pd

from model.preprocess import preprocess_input

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "xgb_car_price_pipeline.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


@lru_cache(maxsize=1)
def load_metadata() -> dict:
    # تحميل البيانات الوصفية وثوابت التدريب مرة واحدة في الذاكرة
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found at: {METADATA_PATH}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def load_model():
    # تحميل خط النموذج المدرب مرة واحدة لتفادي إعادة القراءة من القرص في كل طلب
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
    return joblib.load(MODEL_PATH)


def inference(data: dict | pd.DataFrame) -> float | list[float]:
    metadata = load_metadata()
    model = load_model()

    # تجهيز المدخلات وفق نفس السنة المرجعية وقواعد التدريب
    features = preprocess_input(
        data,
        reference_year=int(metadata["reference_year"]),
    )

    # التنبؤ وفرض الحد الأدنى للسوق لمنع المخرجات السالبة في الحالات الحدية
    min_price = float(metadata["min_price"])
    raw_predictions = model.predict(features)
    predictions = [round(max(float(pred), min_price), 2) for pred in raw_predictions]

    return predictions[0] if isinstance(data, dict) else predictions