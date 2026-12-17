import pandas as pd

CAT_COLS = [
    "manufacturer",
    "condition",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state",
]

FEATURE_COLUMNS = [
    "manufacturer",
    "condition",
    "cylinders",
    "fuel",
    "odometer",
    "title_status",
    "transmission",
    "drive",
    "type",
    "paint_color",
    "state",
    "car_age",
    "miles_per_year",
]


def preprocess_input(
    data: dict | pd.DataFrame, reference_year: int = 2026
) -> pd.DataFrame:
    # تحويل المدخل إلى DataFrame معزول لمنع تعديل بيانات المستدعي الأصلية
    if isinstance(data, dict):
        df = pd.DataFrame([data])
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError("Input data must be a dictionary or a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input data cannot be empty.")

    # التحقق من وجود الأعمدة الأساسية المطلوبة قبل تنفيذ أي تحويلات
    required_base = set(CAT_COLS) | {"cylinders", "odometer"}
    missing = required_base - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if "year" not in df.columns and "car_age" not in df.columns:
        raise ValueError("Input must include either 'year' or 'car_age'.")

    # اشتقاق عمر السيارة وفق السنة المرجعية للتدريب لمنع الانجراف الزمني
    if "year" in df.columns:
        years = pd.to_numeric(df["year"], errors="raise").astype(float)
        if years.isnull().any() or years.isin([float("inf"), float("-inf")]).any():
            raise ValueError("'year' must be a valid finite number.")
        if (years < 1900).any() or (years > reference_year).any():
            raise ValueError(f"'year' must be between 1900 and {reference_year}.")
        df["car_age"] = reference_year - years
    else:
        df["car_age"] = pd.to_numeric(df["car_age"], errors="raise").astype(float)
        if (df["car_age"] < 0).any():
            raise ValueError("'car_age' cannot be negative.")

    # التحقق الصارم من سلامة القيم الرقمية وتطابقها مع قواعد التنظيف
    df["cylinders"] = pd.to_numeric(df["cylinders"], errors="raise").astype(float)
    df["odometer"] = pd.to_numeric(df["odometer"], errors="raise").astype(float)

    numeric_check = df[["cylinders", "odometer", "car_age"]]
    if (
        numeric_check.isnull().any().any()
        or numeric_check.isin([float("inf"), float("-inf")]).any().any()
    ):
        raise ValueError("Numeric features must be finite non-null values.")
    if (df["cylinders"] <= 0).any():
        raise ValueError("'cylinders' must be greater than 0.")
    if (df["odometer"] <= 0).any():
        raise ValueError("'odometer' must be greater than 0.")

    # توحيد صيغة النصوص ومعالجة القيم الفارغة لتطابق فئات بيانات التدريب
    for col in CAT_COLS:
        cleaned = df[col].fillna("unknown").astype(str).str.strip().str.lower()
        df[col] = cleaned.replace("", "unknown")

    # حساب معدل الاستهلاك السنوي بنفس المعادلة الحتمية المستخدمة في التدريب
    df["miles_per_year"] = df["odometer"] / df["car_age"].clip(lower=1)

    return df[FEATURE_COLUMNS]