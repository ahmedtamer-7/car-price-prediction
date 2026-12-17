import base64
from pathlib import Path
import streamlit as st

from model.predict import inference, load_metadata

TEST_R2 = 0.8567
TEST_MAE = 2895.0
TEST_RMSE = 4618.0

ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "cars"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_IMAGE_BYTES = 12 * 1024 * 1024

# مواصفات مرجعية مطابقة للسيارات الست في الصورة الجماعية لتعبئة النموذج بنقرة واحدة
SHOWCASE_VEHICLES = [
    {
        "id": "mercedes",
        "tier": "Luxury",
        "name": "Mercedes-Benz",
        "subtitle": "Executive Sedan Benchmark",
        "specs": {
            "manufacturer": ("mercedes-benz", "mercedes"),
            "year": 2019,
            "odometer": 38_000,
            "cylinders": (6, 4),
            "type": ("sedan",),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("rwd", "4wd"),
            "condition": ("excellent", "good"),
            "title_status": ("clean",),
            "paint_color": ("red", "black"),
            "state": ("ca",),
        },
    },
    {
        "id": "bmw",
        "tier": "Luxury",
        "name": "BMW",
        "subtitle": "Performance Luxury Coupe",
        "specs": {
            "manufacturer": ("bmw",),
            "year": 2018,
            "odometer": 44_000,
            "cylinders": (6, 4),
            "type": ("coupe", "sedan"),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("rwd", "4wd"),
            "condition": ("excellent", "good"),
            "title_status": ("clean",),
            "paint_color": ("grey", "black"),
            "state": ("ny", "ca"),
        },
    },
    {
        "id": "dodge",
        "tier": "Performance",
        "name": "Dodge",
        "subtitle": "American Muscle Coupe",
        "specs": {
            "manufacturer": ("dodge",),
            "year": 2018,
            "odometer": 52_000,
            "cylinders": (8, 6),
            "type": ("coupe", "sedan"),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("rwd", "fwd"),
            "condition": ("good",),
            "title_status": ("clean",),
            "paint_color": ("black", "red"),
            "state": ("tx",),
        },
    },
    {
        "id": "hyundai",
        "tier": "Mid-Range",
        "name": "Hyundai",
        "subtitle": "Sport Compact Sedan",
        "specs": {
            "manufacturer": ("hyundai",),
            "year": 2020,
            "odometer": 41_000,
            "cylinders": (4, 6),
            "type": ("sedan",),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("fwd",),
            "condition": ("excellent", "good"),
            "title_status": ("clean",),
            "paint_color": ("white", "silver"),
            "state": ("fl", "ca"),
        },
    },
    {
        "id": "toyota",
        "tier": "Utility",
        "name": "Toyota",
        "subtitle": "High-Retention Pickup",
        "specs": {
            "manufacturer": ("toyota",),
            "year": 2017,
            "odometer": 64_000,
            "cylinders": (6, 4),
            "type": ("pickup", "truck"),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("4wd", "rwd"),
            "condition": ("good",),
            "title_status": ("clean",),
            "paint_color": ("brown", "white"),
            "state": ("ca",),
        },
    },
    {
        "id": "gmc",
        "tier": "Utility",
        "name": "GMC",
        "subtitle": "Heavy-Duty Pickup Segment",
        "specs": {
            "manufacturer": ("gmc",),
            "year": 2018,
            "odometer": 68_000,
            "cylinders": (8, 6),
            "type": ("pickup", "truck"),
            "fuel": ("gas",),
            "transmission": ("automatic",),
            "drive": ("4wd", "rwd"),
            "condition": ("good",),
            "title_status": ("clean",),
            "paint_color": ("red", "black"),
            "state": ("tx",),
        },
    },
]

DEFAULT_SPECS = SHOWCASE_VEHICLES[0]["specs"]

st.set_page_config(page_title="AutoValue | Car Price Intelligence", layout="wide")

# تطبيق تصميم Apple Pro الداكن مع قسم افتتاحي ممتد بعرض الشاشة الكامل ووضوح أعلى للخلفية
st.markdown(
    """<style>
html, body, [class*="css"], .stApp {
    font-family: -apple-system, BlinkMacSystemFont, "SF Pro Display",
                 "SF Pro Text", "Helvetica Neue", Helvetica, Arial, sans-serif;
    background-color: #000000;
    color: #F5F5F7;
    -webkit-font-smoothing: antialiased;
    overflow-x: clip !important;
}
[data-testid="stAppViewContainer"], section.main {
    overflow-x: clip !important;
}
header[data-testid="stHeader"] {
    background-color: rgba(0, 0, 0, 0.72) !important;
    backdrop-filter: blur(10px);
}
.block-container {
    max-width: 1180px;
    padding-top: 2rem;
    padding-bottom: 4rem;
    overflow: visible !important;
}
.apple-hero {
    position: relative;
    width: 100vw !important;
    max-width: 100vw !important;
    margin-left: calc(50% - 50vw) !important;
    margin-right: calc(50% - 50vw) !important;
    margin-top: -2rem;
    margin-bottom: 2.8rem;
    min-height: 540px;
    border-radius: 0 !important;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
    overflow: hidden;
    display: flex;
    align-items: center;
    justify-content: center;
    background-color: #09090B;
}
.apple-hero-bg {
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    background-size: cover;
    background-position: center 62%;
    background-repeat: no-repeat;
    opacity: 0.85;
    z-index: 0;
}
.apple-hero-overlay {
    position: absolute;
    inset: 0;
    background: linear-gradient(
        180deg,
        rgba(0, 0, 0, 0.44) 0%,
        rgba(0, 0, 0, 0.22) 46%,
        rgba(0, 0, 0, 0.36) 76%,
        rgba(0, 0, 0, 0.94) 100%
    );
    z-index: 1;
}
.apple-hero-content {
    position: relative;
    z-index: 2;
    width: 100%;
    max-width: 820px;
    margin: 0 auto;
    padding: 3.5rem 2rem;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center !important;
}
.apple-eyebrow {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: #F5F5F7;
    margin-bottom: 0.75rem;
    text-align: center !important;
    text-shadow: 0 2px 14px rgba(0, 0, 0, 0.85);
}
.apple-headline {
    font-size: clamp(2.6rem, 5vw, 4.1rem);
    font-weight: 600;
    letter-spacing: -0.03em;
    line-height: 1.06;
    color: #FFFFFF;
    margin: 0 0 1rem 0;
    text-align: center !important;
    text-shadow: 0 4px 26px rgba(0, 0, 0, 0.9);
}
.apple-subhead {
    font-size: 1.15rem;
    font-weight: 400;
    letter-spacing: -0.01em;
    color: #F5F5F7;
    max-width: 650px;
    margin: 0 auto 1.75rem auto;
    line-height: 1.5;
    text-align: center !important;
    text-shadow: 0 2px 18px rgba(0, 0, 0, 0.92);
}
.apple-metrics-pill {
    display: inline-flex;
    flex-wrap: wrap;
    justify-content: center;
    gap: 22px;
    background: rgba(12, 12, 14, 0.74);
    backdrop-filter: blur(16px);
    -webkit-backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-radius: 980px;
    padding: 10px 28px;
    font-size: 0.9rem;
    font-weight: 500;
    color: #FFFFFF;
    box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45);
}
.apple-metrics-pill span {
    color: #A1A1A6;
    font-weight: 400;
    margin-right: 6px;
}
.section-header {
    margin: 2.2rem 0 1.25rem 0;
    text-align: center !important;
}
.section-title {
    font-size: 1.75rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    color: #F5F5F7;
    margin: 0;
    text-align: center !important;
}
.section-desc {
    font-size: 0.96rem;
    color: #86868B;
    margin-top: 6px;
    text-align: center !important;
}
.car-card {
    background: #161617;
    border-radius: 20px;
    border: 1px solid rgba(255, 255, 255, 0.08);
    overflow: hidden;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.45);
    margin-bottom: 10px;
}
.car-media {
    width: 100%;
    aspect-ratio: 16 / 10;
    background: linear-gradient(145deg, #0D0D0F 0%, #242426 100%);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    overflow: hidden;
}
.car-media img {
    width: 100% !important;
    height: 100% !important;
    max-width: none !important;
    object-fit: cover !important;
    display: block;
}
.car-fallback-note {
    font-size: 0.72rem;
    color: #86868B;
    letter-spacing: 0.04em;
    margin-top: 8px;
}
.car-body {
    padding: 16px 18px 18px 18px;
    text-align: left;
}
.car-tier {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #2997FF;
    margin-bottom: 4px;
}
.car-name {
    font-size: 1.15rem;
    font-weight: 600;
    letter-spacing: -0.015em;
    color: #F5F5F7;
    margin: 0 0 3px 0;
}
.car-subtitle {
    font-size: 0.85rem;
    color: #A1A1A6;
    margin: 0;
}
div[data-testid="stForm"] {
    background-color: #161617;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 24px;
    padding: 30px 28px 24px 28px;
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.5);
}
div[data-testid="stForm"] label p {
    color: #E5E5EA !important;
    font-size: 0.86rem !important;
    font-weight: 500 !important;
}
div[data-testid="stButton"] {
    width: 100% !important;
}
div[data-testid="stButton"] > button {
    width: 100% !important;
    border-radius: 980px !important;
    background-color: rgba(255, 255, 255, 0.04) !important;
    border: 1px solid rgba(41, 151, 255, 0.55) !important;
    color: #2997FF !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    padding: 0.48rem 1.2rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stButton"] > button:hover {
    background-color: #0071E3 !important;
    border-color: #0071E3 !important;
    color: #FFFFFF !important;
}
div[data-testid="stFormSubmitButton"] {
    display: flex;
    justify-content: center;
    margin-top: 12px;
}
div[data-testid="stFormSubmitButton"] > button {
    border-radius: 980px !important;
    background-color: #0071E3 !important;
    border: none !important;
    color: #FFFFFF !important;
    font-size: 0.98rem !important;
    font-weight: 500 !important;
    letter-spacing: -0.01em !important;
    padding: 0.65rem 2.6rem !important;
    transition: all 0.2s ease !important;
}
div[data-testid="stFormSubmitButton"] > button:hover {
    background-color: #0077ED !important;
}
.valuation-card {
    background: linear-gradient(135deg, #161617 0%, #0A0A0C 100%);
    border: 1px solid rgba(41, 151, 255, 0.35);
    border-radius: 24px;
    padding: 34px 36px;
    color: #F5F5F7;
    margin-top: 24px;
    margin-bottom: 18px;
    text-align: center !important;
    box-shadow: 0 16px 44px rgba(0, 0, 0, 0.6);
}
.valuation-label {
    font-size: 0.78rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #2997FF;
    margin-bottom: 10px;
}
.valuation-price {
    font-size: clamp(2.5rem, 4.2vw, 3.4rem);
    font-weight: 600;
    letter-spacing: -0.03em;
    color: #FFFFFF;
    margin: 0;
    line-height: 1.05;
}
.valuation-range {
    font-size: 0.98rem;
    color: #A1A1A6;
    margin-top: 10px;
}
.metric-box {
    background: #161617;
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 18px;
    padding: 18px 20px;
    text-align: center !important;
}
.metric-box-label {
    font-size: 0.76rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #86868B;
    margin-bottom: 6px;
}
.metric-box-value {
    font-size: 1.45rem;
    font-weight: 600;
    letter-spacing: -0.02em;
    color: #F5F5F7;
}
</style>""",
    unsafe_allow_html=True,
)


def _format_label(value: str, uppercase: bool = False) -> str:
    # تنسيق أسماء العرض للمستخدم دون المساس بالقيمة الخام المرسلة للنموذج
    if uppercase:
        return value.upper()
    return value.replace("_", " ").title()


def _safe_choice(options: list, candidates: tuple):
    # اختيار أول قيمة متوفرة فعلياً داخل فئات النموذج لمنع أي خطأ تطابق
    for item in candidates:
        if item in options:
            return item
    return options[0]


def _apply_preset(specs: dict, metadata: dict) -> None:
    # تحديث حقول النموذج عبر Session State قبل إعادة الرسم دون تحذيرات تعارض
    categories = metadata["categories"]
    cylinders_options = metadata["cylinders"]
    reference_year = int(metadata["reference_year"])

    st.session_state["input_manufacturer"] = _safe_choice(
        categories["manufacturer"], specs["manufacturer"]
    )
    st.session_state["input_year"] = min(max(int(specs["year"]), 1990), reference_year)
    st.session_state["input_odometer"] = min(max(int(specs["odometer"]), 1), 400_000)
    st.session_state["input_cylinders"] = _safe_choice(
        cylinders_options, specs["cylinders"]
    )
    st.session_state["input_type"] = _safe_choice(categories["type"], specs["type"])
    st.session_state["input_fuel"] = _safe_choice(categories["fuel"], specs["fuel"])
    st.session_state["input_transmission"] = _safe_choice(
        categories["transmission"], specs["transmission"]
    )
    st.session_state["input_drive"] = _safe_choice(categories["drive"], specs["drive"])
    st.session_state["input_condition"] = _safe_choice(
        categories["condition"], specs["condition"]
    )
    st.session_state["input_title_status"] = _safe_choice(
        categories["title_status"], specs["title_status"]
    )
    st.session_state["input_paint_color"] = _safe_choice(
        categories["paint_color"], specs["paint_color"]
    )
    st.session_state["input_state"] = _safe_choice(categories["state"], specs["state"])


@st.cache_data(show_spinner=False)
def _encode_image_file(file_path: str, mtime_ns: int) -> str | None:
    # تخزين مؤقت لترميز الصورة مرتبط بوقت التعديل لسرعة الأداء وتحديث الصور فوراً عند تعديلها
    path = Path(file_path)
    try:
        raw = path.read_bytes()
        if len(raw) > MAX_IMAGE_BYTES:
            return None
        ext = path.suffix.lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else f"image/{ext.lstrip('.')}"
        encoded = base64.b64encode(raw).decode("ascii")
        return f"data:{mime};base64,{encoded}"
    except OSError:
        return None


def _load_image_uri(image_stem: str) -> str | None:
    # مطابقة غير حساسة لحالة الأحرف لضمان التوافق بين Windows محلياً وخوادم Linux السحابية
    if not ASSETS_DIR.is_dir():
        return None
    target = image_stem.lower()
    try:
        for candidate in ASSETS_DIR.iterdir():
            if (
                candidate.is_file()
                and candidate.stem.lower() == target
                and candidate.suffix.lower() in ALLOWED_EXTENSIONS
            ):
                return _encode_image_file(str(candidate), candidate.stat().st_mtime_ns)
    except OSError:
        return None
    return None


def _render_section_header(title: str, description: str) -> str:
    return "".join(
        [
            '<div class="section-header">',
            f'<div class="section-title">{title}</div>',
            f'<div class="section-desc">{description}</div>',
            "</div>",
        ]
    )


def _render_vehicle_card(vehicle: dict) -> str:
    # بناء بطاقة السيارة مع صورة محلية أو بديل متجهي نظيف إذا لم تُضاف الصورة بعد
    image_uri = _load_image_uri(vehicle["id"])
    if image_uri:
        media_html = f'<img src="{image_uri}" alt="{vehicle["name"]}" />'
    else:
        media_html = "".join(
            [
                '<svg width="112" height="44" viewBox="0 0 120 48" fill="none" ',
                'xmlns="http://www.w3.org/2000/svg">',
                '<path d="M14 32H106C108.5 32 110 30 110 27.5C110 24 106 21.5 98 20.5',
                'L82 11C78 8.8 72 8 64 8H42C35 8 29 10.5 23 15.5L13 21.5',
                'C10.5 23 10 25.5 10 28C10 30.5 11.5 32 14 32Z" ',
                'stroke="#F5F5F7" stroke-width="2.2" stroke-linejoin="round"/>',
                '<circle cx="31" cy="33" r="6.5" fill="#161617" stroke="#F5F5F7" stroke-width="2.2"/>',
                '<circle cx="89" cy="33" r="6.5" fill="#161617" stroke="#F5F5F7" stroke-width="2.2"/>',
                "</svg>",
                f'<div class="car-fallback-note">assets/cars/{vehicle["id"]}.jpg</div>',
            ]
        )

    return "".join(
        [
            '<div class="car-card">',
            f'<div class="car-media">{media_html}</div>',
            '<div class="car-body">',
            f'<div class="car-tier">{vehicle["tier"]}</div>',
            f'<div class="car-name">{vehicle["name"]}</div>',
            f'<div class="car-subtitle">{vehicle["subtitle"]}</div>',
            "</div>",
            "</div>",
        ]
    )


try:
    metadata = load_metadata()
except FileNotFoundError as exc:
    st.error(f"System initialization failed: {exc}")
    st.stop()

categories = metadata["categories"]
cylinders_options = metadata["cylinders"]
reference_year = int(metadata["reference_year"])
min_price = float(metadata["min_price"])

if "input_manufacturer" not in st.session_state:
    _apply_preset(DEFAULT_SPECS, metadata)

# استخدام div بخلفية CSS بدل وسم img لتجاوز قيود أبعاد Streamlit وضمان التغطية بعرض الشاشة الكامل
hero_uri = _load_image_uri("hero")
hero_bg_html = (
    f'<div class="apple-hero-bg" style="background-image: url(\'{hero_uri}\');"></div>'
    if hero_uri
    else ""
)

hero_html = "".join(
    [
        '<div class="apple-hero">',
        hero_bg_html,
        '<div class="apple-hero-overlay"></div>',
        '<div class="apple-hero-content">',
        '<div class="apple-eyebrow">Machine Learning Market Intelligence</div>',
        '<div class="apple-headline">Precision Car Valuation.</div>',
        '<div class="apple-subhead">',
        "Instant used vehicle pricing powered by a tuned XGBoost pipeline trained on "
        "Craigslist market data across luxury, performance, and utility segments.",
        "</div>",
        '<div class="apple-metrics-pill">',
        f"<div><span>Test R2</span>{TEST_R2:.4f}</div>",
        f"<div><span>MAE</span>${TEST_MAE:,.0f}</div>",
        f"<div><span>RMSE</span>${TEST_RMSE:,.0f}</div>",
        "</div>",
        "</div>",
        "</div>",
    ]
)
st.markdown(hero_html, unsafe_allow_html=True)

# معرض السيارات الفاخرة والمتوسطة مع إمكانية تحميل المواصفات مباشرة في النموذج
st.markdown(
    _render_section_header(
        "Featured Market Segments",
        "Select a luxury, performance, or utility benchmark to pre-fill specifications below.",
    ),
    unsafe_allow_html=True,
)

for row_start in range(0, len(SHOWCASE_VEHICLES), 3):
    cols = st.columns(3, gap="medium")
    for col, vehicle in zip(cols, SHOWCASE_VEHICLES[row_start : row_start + 3]):
        with col:
            st.markdown(_render_vehicle_card(vehicle), unsafe_allow_html=True)
            st.button(
                f"Load {vehicle['name']}",
                key=f"preset_{vehicle['id']}",
                on_click=_apply_preset,
                args=(vehicle["specs"], metadata),
            )

# نموذج إدخال مواصفات السيارة داخل بطاقة داكنة مرتفعة التباين
st.markdown(
    _render_section_header(
        "Configure Vehicle Specifications",
        "Adjust specifications and run the inference pipeline for an exact market valuation.",
    ),
    unsafe_allow_html=True,
)

with st.form("valuation_form"):
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        manufacturer = st.selectbox(
            "Manufacturer",
            options=categories["manufacturer"],
            key="input_manufacturer",
            format_func=_format_label,
        )
        year = st.number_input(
            "Model Year",
            min_value=1990,
            max_value=reference_year,
            step=1,
            key="input_year",
        )
        odometer = st.number_input(
            "Odometer (Miles)",
            min_value=1,
            max_value=400_000,
            step=1_000,
            key="input_odometer",
        )
        cylinders = st.selectbox(
            "Cylinders",
            options=cylinders_options,
            key="input_cylinders",
        )

    with col2:
        vehicle_type = st.selectbox(
            "Vehicle Type",
            options=categories["type"],
            key="input_type",
            format_func=_format_label,
        )
        fuel = st.selectbox(
            "Fuel Type",
            options=categories["fuel"],
            key="input_fuel",
            format_func=_format_label,
        )
        transmission = st.selectbox(
            "Transmission",
            options=categories["transmission"],
            key="input_transmission",
            format_func=_format_label,
        )
        drive = st.selectbox(
            "Drivetrain",
            options=categories["drive"],
            key="input_drive",
            format_func=lambda v: _format_label(v, uppercase=v != "unknown"),
        )

    with col3:
        condition = st.selectbox(
            "Condition",
            options=categories["condition"],
            key="input_condition",
            format_func=_format_label,
        )
        title_status = st.selectbox(
            "Title Status",
            options=categories["title_status"],
            key="input_title_status",
            format_func=_format_label,
        )
        paint_color = st.selectbox(
            "Paint Color",
            options=categories["paint_color"],
            key="input_paint_color",
            format_func=_format_label,
        )
        state = st.selectbox(
            "US State",
            options=categories["state"],
            key="input_state",
            format_func=lambda v: _format_label(v, uppercase=True),
        )

    submitted = st.form_submit_button("Estimate Market Price")

if submitted:
    payload = {
        "year": int(year),
        "manufacturer": manufacturer,
        "condition": condition,
        "cylinders": int(cylinders),
        "fuel": fuel,
        "odometer": float(odometer),
        "title_status": title_status,
        "transmission": transmission,
        "drive": drive,
        "type": vehicle_type,
        "paint_color": paint_color,
        "state": state,
    }

    try:
        predicted_price = inference(payload)
    except (ValueError, TypeError, FileNotFoundError) as exc:
        st.error(f"Valuation error: {exc}")
    else:
        low_estimate = max(predicted_price - TEST_MAE, min_price)
        high_estimate = predicted_price + TEST_MAE
        car_age = reference_year - int(year)
        miles_per_year = float(odometer) / max(car_age, 1)
        floor_status = "Applied" if predicted_price <= min_price else "Not Required"

        valuation_html = "".join(
            [
                '<div class="valuation-card">',
                '<div class="valuation-label">Estimated Market Value</div>',
                f'<div class="valuation-price">${predicted_price:,.2f}</div>',
                '<div class="valuation-range">',
                f"Expected Market Range (± MAE): ${low_estimate:,.0f} – ${high_estimate:,.0f}",
                "</div>",
                "</div>",
            ]
        )
        st.markdown(valuation_html, unsafe_allow_html=True)

        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            st.markdown(
                "".join(
                    [
                        '<div class="metric-box">',
                        '<div class="metric-box-label">Vehicle Age</div>',
                        f'<div class="metric-box-value">{car_age} yrs</div>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                "".join(
                    [
                        '<div class="metric-box">',
                        '<div class="metric-box-label">Annual Usage</div>',
                        f'<div class="metric-box-value">{miles_per_year:,.0f} mi/yr</div>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                "".join(
                    [
                        '<div class="metric-box">',
                        '<div class="metric-box-label">Price Floor Guard</div>',
                        f'<div class="metric-box-value">{floor_status}</div>',
                        "</div>",
                    ]
                ),
                unsafe_allow_html=True,
            )