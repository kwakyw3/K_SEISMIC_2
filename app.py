import os
import time
import csv
import re
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
st.set_page_config(page_title="K-SEISMIC | 한반도 지진 분석", page_icon="K", layout="wide")

KOREA_BOUNDS = {"lat0": 32.0, "lat1": 40.5, "lon0": 123.0, "lon1": 132.5}
USGS_URL = "https://earthquake.usgs.gov/fdsnws/event/1/query"
KMA_URL = "https://apihub.kma.go.kr/api/typ01/url/eqk_list.php"
KMA_START = datetime(2001, 3, 1).date()

st.markdown("""
<style>
:root { color-scheme: dark; }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] { background:#000 !important; color:#fff !important; }
[data-testid="stHeader"] { background:#000 !important; }
.block-container { padding-top: 2.4rem !important; padding-bottom: 2rem; max-width: 100% !important; }
[data-testid="stSidebar"] { display:none; }
html, body, [class*="css"], p, label, span, h1, h2, h3, h4, h5, h6 { color:#f4f4f4; }
.stMarkdown, .stCaption, [data-testid="stCaptionContainer"] { color:#aaa !important; }
[data-testid="stMetric"] { background:#080808; border:1px solid #303030; padding:12px 14px; border-radius:4px; }
[data-testid="stMetricLabel"] { color:#aaa !important; }
[data-testid="stMetricValue"] { color:#fff !important; }
/* High-contrast controls: Streamlit's nested spans can otherwise inherit white text. */
.stButton > button, .stDownloadButton > button, .stLinkButton > a,
[data-testid="stFormSubmitButton"] > button, button[kind="primary"], button[kind="secondary"] {
    background:#f2f2f2 !important;
    color:#050505 !important;
    border:1px solid #f2f2f2 !important;
    border-radius:4px !important;
    font-weight:700 !important;
    min-height:2.65rem !important;
    opacity:1 !important;
    box-shadow:none !important;
}
.stButton > button *, .stDownloadButton > button *, .stLinkButton > a *,
[data-testid="stFormSubmitButton"] > button *, button[kind="primary"] *, button[kind="secondary"] * {
    color:#050505 !important;
    fill:#050505 !important;
    opacity:1 !important;
}
.stButton > button:hover, .stDownloadButton > button:hover, .stLinkButton > a:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background:#d8d8d8 !important;
    border-color:#d8d8d8 !important;
}
.stButton > button:focus, .stDownloadButton > button:focus, .stLinkButton > a:focus,
[data-testid="stFormSubmitButton"] > button:focus {
    outline:2px solid #8ab4ff !important;
    outline-offset:2px !important;
}
/* Keep Streamlit's top toolbar controls visible on the black header. */
[data-testid="stToolbar"] button, [data-testid="stToolbar"] button * {
    color:#fff !important;
    fill:#fff !important;
}
.stSelectbox div[data-baseweb="select"] > div, .stDateInput input, .stTextInput input, .stNumberInput input, .stMultiSelect div[data-baseweb="select"] > div { background:#080808 !important; color:#fff !important; border-color:#505050 !important; }
.stSlider [data-baseweb="slider"] { color:#fff !important; }
.stTabs [data-baseweb="tab-list"] { gap:24px; border-bottom:1px solid #383838; }
.stTabs [data-baseweb="tab"] { background:transparent; color:#aaa !important; }
.stTabs [aria-selected="true"] { color:#fff !important; border-bottom:2px solid #fff !important; }
[data-testid="stExpander"] { border:1px solid #333 !important; border-radius:4px !important; background:#050505 !important; }
[data-testid="stDataFrame"], [data-testid="stTable"] { border:1px solid #333; }
hr { border-color:#333 !important; }
.k-header { display:flex; align-items:center; flex-wrap:wrap; gap:22px; min-height:58px; box-sizing:border-box; border-bottom:1px solid #383838; padding:8px 0 16px; margin:0 0 18px 0; overflow:visible; }
.k-brand { display:block; font-size:1.65rem; line-height:1.25; font-weight:800; letter-spacing:-.04em; color:#fff; white-space:nowrap; padding:2px 0; }
.k-tagline { color:#aaa; font-size:.92rem; border-left:1px solid #555; padding-left:20px; }
.k-panel { background:#050505; border:1px solid #383838; border-radius:5px; padding:14px 16px; height:100%; }
.k-panel-title { font-size:1.08rem; font-weight:750; padding-bottom:10px; margin-bottom:10px; border-bottom:1px solid #333; }
.k-muted { color:#999; font-size:.82rem; }
.k-big-number { font-size:2rem; font-weight:800; color:#fff; }
.k-divider { border-top:1px solid #333; margin:10px 0; }
.event-card { background:#070707; border:1px solid #333; border-radius:4px; padding:12px 14px; margin:7px 0; }
.location-title { color:#fff !important; font-weight:750 !important; font-size:1rem !important; }
@media (max-width: 900px) { .k-header {display:block;} .k-tagline {border:0;padding:6px 0;} }

/* Contrast pass: date pickers/popovers, alerts, Plotly charts and toolbars. */
/* Streamlit alerts must stay dark; the default blue info box had white-on-pale text. */
[data-testid="stAlert"], [data-testid="stAlert"] > div {
    background:#101010 !important; color:#ffffff !important;
    border:1px solid #555 !important; border-radius:5px !important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] span,
[data-testid="stAlert"] div, [data-testid="stAlert"] svg {
    color:#ffffff !important; fill:#ffffff !important;
}
/* Calendar popover is intentionally white, so all calendar text is black. */
[data-baseweb="popover"] [data-baseweb="calendar"],
[data-baseweb="popover"] [data-baseweb="calendar"] * {
    color:#111111 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] {
    background:#ffffff !important; border:1px solid #d0d0d0 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button,
[data-baseweb="popover"] [data-baseweb="calendar"] button * {
    color:#111111 !important; fill:#111111 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button:hover {
    background:#e8e8e8 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-selected="true"],
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-selected="true"] * {
    background:#111111 !important; color:#ffffff !important;
}
/* Dropdown menus use the black surface convention. */
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] [role="option"],
[data-baseweb="popover"] [role="option"] * {
    background:#080808 !important; color:#ffffff !important;
}
[data-baseweb="popover"] [role="option"][aria-selected="true"] {
    background:#292929 !important;
}
/* Plotly SVG text and modebar icons were inheriting dark defaults. */
.js-plotly-plot .plotly text,
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text,
.js-plotly-plot .plotly .gtitle,
.js-plotly-plot .plotly .xtitle,
.js-plotly-plot .plotly .ytitle,
.js-plotly-plot .plotly .legend text,
.js-plotly-plot .plotly .colorbar text {
    fill:#ffffff !important;
}
.js-plotly-plot .plotly .modebar-btn path,
.js-plotly-plot .plotly .modebar-btn svg {
    fill:#ffffff !important; color:#ffffff !important;
}
.js-plotly-plot .plotly .modebar-btn:hover path { fill:#9fc5ff !important; }
.js-plotly-plot .plotly .gridlayer path { stroke:#292929 !important; }
.js-plotly-plot .plotly .zerolinelayer path { stroke:#555555 !important; }
/* Make all ordinary controls readable regardless of Streamlit's nested spans. */
.stButton button, .stDownloadButton button, .stLinkButton a,
[data-testid="stFormSubmitButton"] button {
    background:#f2f2f2 !important; color:#050505 !important;
    border:1px solid #f2f2f2 !important; opacity:1 !important;
}
.stButton button *, .stDownloadButton button *, .stLinkButton a *,
[data-testid="stFormSubmitButton"] button * {
    color:#050505 !important; fill:#050505 !important; opacity:1 !important;
}
/* Native and Streamlit toolbar controls sit on black: white glyphs. */
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] button *,
[data-testid="stHeader"] button,
[data-testid="stHeader"] button * {
    background:transparent !important; color:#ffffff !important;
    fill:#ffffff !important; opacity:1 !important;
}
/* Tab labels and checkbox/radio labels stay white on the black app surface. */
.stTabs [data-baseweb="tab"],
.stCheckbox label, .stRadio label, .stToggle label,
.stSelectbox label, .stDateInput label, .stSlider label {
    color:#ffffff !important;
}

/* Force Streamlit's header / top-left navigation icons to render white.
   Some Streamlit icons are stroke-only SVGs, not filled paths. */
[data-testid="stHeader"] button,
[data-testid="stHeader"] button svg,
[data-testid="stHeader"] button svg *,
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] button svg,
[data-testid="stToolbar"] button svg *,
[data-testid="collapsedControl"] button,
[data-testid="collapsedControl"] button svg,
[data-testid="collapsedControl"] button svg * {
    color:#ffffff !important;
    fill:#ffffff !important;
    stroke:#ffffff !important;
    opacity:1 !important;
    visibility:visible !important;
}
[data-testid="stHeader"] button:hover,
[data-testid="stToolbar"] button:hover { background:#242424 !important; }

/* Calendar: explicitly override disabled-day opacity and inherited pale colors. */
[data-baseweb="popover"] [data-baseweb="calendar"],
[data-baseweb="popover"] [data-baseweb="calendar"] > div,
[data-baseweb="popover"] [data-baseweb="calendar"] [role="grid"],
[data-baseweb="popover"] [data-baseweb="calendar"] [role="row"],
[data-baseweb="popover"] [data-baseweb="calendar"] [role="gridcell"] {
    background:#ffffff !important;
    color:#111111 !important;
    opacity:1 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button,
[data-baseweb="popover"] [data-baseweb="calendar"] button *,
[data-baseweb="popover"] [data-baseweb="calendar"] [role="gridcell"] *,
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-label] {
    color:#111111 !important;
    fill:#111111 !important;
    stroke:#111111 !important;
    opacity:1 !important;
    text-shadow:none !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button:disabled,
[data-baseweb="popover"] [data-baseweb="calendar"] button[aria-disabled="true"],
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-disabled="true"],
[data-baseweb="popover"] [data-baseweb="calendar"] [data-disabled="true"] {
    color:#777777 !important;
    opacity:1 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button:disabled *,
[data-baseweb="popover"] [data-baseweb="calendar"] button[aria-disabled="true"] * {
    color:#777777 !important;
    opacity:1 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] button:hover:not(:disabled) {
    background:#e5e5e5 !important;
}
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-selected="true"],
[data-baseweb="popover"] [data-baseweb="calendar"] [aria-selected="true"] * {
    background:#111111 !important;
    color:#ffffff !important;
    opacity:1 !important;
}

/* High-contrast Plotly axes, grid lines, chart titles and toolbar glyphs. */
.js-plotly-plot .plotly .xlines path,
.js-plotly-plot .plotly .ylines path,
.js-plotly-plot .plotly .xaxislayer-above path,
.js-plotly-plot .plotly .yaxislayer-above path {
    stroke:#bdbdbd !important;
}
.js-plotly-plot .plotly .gridlayer path { stroke:#343434 !important; stroke-width:1px !important; }
.js-plotly-plot .plotly .zerolinelayer path { stroke:#777777 !important; stroke-width:1.2px !important; }
.js-plotly-plot .plotly text,
.js-plotly-plot .plotly .xtick text,
.js-plotly-plot .plotly .ytick text,
.js-plotly-plot .plotly .gtitle,
.js-plotly-plot .plotly .xtitle,
.js-plotly-plot .plotly .ytitle,
.js-plotly-plot .plotly .legend text,
.js-plotly-plot .plotly .colorbar text {
    fill:#ffffff !important;
    opacity:1 !important;
}
.js-plotly-plot .plotly .modebar-btn,
.js-plotly-plot .plotly .modebar-btn svg,
.js-plotly-plot .plotly .modebar-btn path {
    color:#ffffff !important;
    fill:#ffffff !important;
    stroke:#ffffff !important;
    opacity:1 !important;
}
.js-plotly-plot .plotly .modebar-btn:hover path { fill:#9fc5ff !important; stroke:#9fc5ff !important; }

</style>
""", unsafe_allow_html=True)

st.markdown('<div class="k-header"><div class="k-brand">K-SEISMIC</div><div class="k-tagline">한반도 지진 모니터링 및 지진파 분석 플랫폼</div></div>', unsafe_allow_html=True)


def get_api_key():
    """Read key from Streamlit Secrets (cloud) or environment/.env (local). Never request it from visitors."""
    try:
        key = st.secrets.get("KMA_API_KEY", "")
    except Exception:
        key = ""
    return key or os.getenv("KMA_API_KEY", "")


def parse_kma_text(raw):
    rows = []
    record_start = re.compile(
        r"(?<!\d)([23],\s*\d{12},\s*\d+,\s*\d{14}(?:\.\d+)?,\s*[-+]?\d+(?:\.\d+)?,\s*[-+]?\d+(?:\.\d+)?,\s*[-+]?\d+(?:\.\d+)?,)"
    )
    for raw_line in raw.splitlines():
        match = record_start.search(raw_line.strip())
        if not match:
            continue
        line = raw_line.strip()[match.start(1):].strip()
        if line.endswith(",="):
            line = line[:-2]
        try:
            parts = [str(x).strip().strip('"') for x in next(csv.reader([line], skipinitialspace=True))]
        except (csv.Error, StopIteration):
            continue
        if len(parts) < 8:
            continue
        tp, tm_fc, seq, tm_eqk_msc, mt, lat, lon, loc = parts[:8]
        event_time = pd.to_datetime(tm_eqk_msc, format="%Y%m%d%H%M%S.%f", errors="coerce")
        if pd.isna(event_time):
            event_time = pd.to_datetime(tm_eqk_msc, format="%Y%m%d%H%M%S", errors="coerce")
        if pd.isna(event_time):
            continue
        try:
            rows.append({
                "출처": "기상청(KMA)", "id": f"KMA-{tp}-{seq}-{tm_eqk_msc}", "kma_tp": int(tp),
                "발생시각_UTC": event_time.tz_localize("Asia/Seoul").tz_convert("UTC"),
                "규모": pd.to_numeric(mt, errors="coerce"), "발생위치": loc or "위치 정보 없음",
                "경도": pd.to_numeric(lon, errors="coerce"), "위도": pd.to_numeric(lat, errors="coerce"),
                "깊이_km": pd.NA, "상세정보": None,
            })
        except (ValueError, TypeError):
            continue
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["발생시각_UTC", "규모", "위도", "경도"])
    return df


@st.cache_data(ttl=300, show_spinner=False)
def get_kma(start_date, end_date, api_key):
    if not api_key:
        return pd.DataFrame(), "인증키 미설정: 관리자가 Streamlit Secrets에 KMA_API_KEY를 등록해야 합니다.", []
    session = requests.Session()
    chunks, failures = [], []
    for year in range(start_date.year, end_date.year + 1):
        chunk_start = max(start_date, datetime(year, 1, 1).date())
        chunk_end = min(end_date, datetime(year, 12, 31).date())
        params = {"tm1": chunk_start.strftime("%Y%m%d") + "0000", "tm2": chunk_end.strftime("%Y%m%d") + "2359", "disp": "1", "help": "0", "authKey": api_key}
        response, error = None, None
        for attempt in range(3):
            try:
                response = session.get(KMA_URL, params=params, timeout=(8, 35))
                response.raise_for_status()
                error = None
                break
            except requests.RequestException as exc:
                status = getattr(getattr(exc, "response", None), "status_code", "연결 오류")
                error = f"HTTP {status}"
                if attempt < 2:
                    time.sleep(1.5 * (attempt + 1))
        if error:
            failures.append(f"{year}년: 요청 실패({error})")
            continue
        parsed = parse_kma_text(response.text)
        if parsed.empty:
            failures.append(f"{year}년: 응답은 받았으나 데이터 행을 해석하지 못함")
        else:
            chunks.append(parsed)
    result = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    if not result.empty:
        result = result.drop_duplicates(subset=["id"], keep="first")
    return result, ("일부 연도 조회 실패:\n" + "\n".join(failures) if failures else None), failures


@st.cache_data(ttl=300, show_spinner=False)
def get_usgs_korea(start_date, end_date, min_mag):
    params = {
        "format": "geojson", "starttime": f"{start_date:%Y-%m-%d}T00:00:00", "endtime": f"{end_date:%Y-%m-%d}T23:59:59",
        "minmagnitude": float(min_mag), "orderby": "time-asc", "limit": 20000,
        "minlatitude": KOREA_BOUNDS["lat0"], "maxlatitude": KOREA_BOUNDS["lat1"],
        "minlongitude": KOREA_BOUNDS["lon0"], "maxlongitude": KOREA_BOUNDS["lon1"],
    }
    response = requests.get(USGS_URL, params=params, timeout=45)
    response.raise_for_status()
    rows = []
    for feature in response.json().get("features", []):
        prop = feature.get("properties", {}) or {}
        coords = (feature.get("geometry", {}) or {}).get("coordinates") or []
        if len(coords) < 3:
            continue
        rows.append({
            "출처": "USGS(보조)", "id": feature.get("id"),
            "발생시각_UTC": pd.to_datetime(prop.get("time"), unit="ms", utc=True, errors="coerce"),
            "규모": prop.get("mag"), "발생위치": prop.get("place") or "위치 정보 없음",
            "경도": coords[0], "위도": coords[1], "깊이_km": coords[2], "상세정보": prop.get("url"),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.dropna(subset=["발생시각_UTC", "규모", "위도", "경도"])
    return df


def enrich(df):
    if df.empty:
        return df
    out = df.copy()
    out["발생시각(KST)"] = pd.to_datetime(out["발생시각_UTC"], utc=True).dt.tz_convert("Asia/Seoul")
    for col in ["규모", "깊이_km", "위도", "경도"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def within_korea(df):
    if df.empty:
        return df
    return df[df["위도"].between(KOREA_BOUNDS["lat0"], KOREA_BOUNDS["lat1"]) & df["경도"].between(KOREA_BOUNDS["lon0"], KOREA_BOUNDS["lon1"])].copy()


# Global query controls: redesigned as a compact horizontal filter bar
today = datetime.now().date()
st.markdown('<div class="k-panel-title">지진 검색 조건</div>', unsafe_allow_html=True)
f1, f2, f3, f4, f5 = st.columns([2.4, 1.25, 1.25, 1.5, 1.1])
with f1:
    date_range = st.date_input("조회 기간", value=(today - timedelta(days=365), today), min_value=KMA_START, max_value=today, help="2001년 3월부터 선택 가능하며 한 번에 최대 5년까지 조회할 수 있습니다.")
with f2:
    min_mag = st.slider("USGS 최소 규모", 0.0, 6.0, 1.0, 0.5)
with f3:
    use_kma = st.checkbox("기상청 자료", value=True)
with f4:
    use_usgs = st.checkbox("USGS 보조자료", value=True)
with f5:
    if st.button("데이터 새로고침", use_container_width=True):
        st.cache_data.clear()
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range
max_end = start_date + relativedelta(years=5)
if start_date > end_date:
    st.error("시작일은 종료일보다 앞서야 합니다.")
    st.stop()
if end_date > max_end:
    st.error("조회 기간은 최대 5년까지 설정할 수 있습니다. 종료일을 줄여 주세요.")
    st.stop()
st.caption("기상청 자료는 연도별로 나누어 조회하며 결과는 5분간 캐시합니다.")

api_key = get_api_key()
if use_kma and not api_key:
    st.error("기상청 인증키가 설정되지 않았습니다. 관리자는 Streamlit 앱의 Settings → Secrets에 KMA_API_KEY를 등록해 주세요.")
    st.stop()
if not use_kma and not use_usgs:
    st.warning("최소 한 개의 데이터 출처를 선택해 주세요.")
    st.stop()

kma_all = pd.DataFrame()
kma_message = None
failed_years = []
if use_kma:
    with st.spinner("기상청 자료를 연도별로 조회하고 있습니다..."):
        kma_all, kma_message, failed_years = get_kma(start_date, end_date, api_key)

# Separate KMA domestic bulletins (TP=3) and overseas notices (TP=2).
kma_domestic = pd.DataFrame()
kma_overseas = pd.DataFrame()
if not kma_all.empty:
    kma_domestic = kma_all[kma_all["kma_tp"] == 3].copy()
    kma_overseas = kma_all[kma_all["kma_tp"] == 2].copy()
    kma_domestic = within_korea(kma_domestic)

usgs_df = pd.DataFrame()
usgs_error = None
if use_usgs:
    try:
        with st.spinner("USGS 한반도 주변 보조자료를 조회하고 있습니다..."):
            usgs_df = get_usgs_korea(start_date, end_date, min_mag)
    except Exception as exc:
        usgs_error = f"USGS 보조자료 조회 실패: {type(exc).__name__}"

main_frames = []
if not kma_domestic.empty:
    main_frames.append(kma_domestic)
if not usgs_df.empty:
    main_frames.append(usgs_df)
data = enrich(pd.concat(main_frames, ignore_index=True)) if main_frames else pd.DataFrame()
overseas = enrich(kma_overseas) if not kma_overseas.empty else pd.DataFrame()

if not data.empty:
    local_start = pd.Timestamp(start_date, tz="Asia/Seoul")
    local_end = pd.Timestamp(end_date, tz="Asia/Seoul") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
    data = data[(data["발생시각(KST)"] >= local_start) & (data["발생시각(KST)"] <= local_end)].copy()

if kma_message:
    st.warning(kma_message)
if usgs_error:
    st.warning(usgs_error)

# 4. Clear data status handling
if data.empty:
    st.error("한반도 분석에 표시할 데이터가 없습니다. 이는 해당 기간에 지진이 없었다는 뜻이 아닙니다.")
    if not failed_years and use_kma and kma_all.empty:
        st.info("기상청 요청은 완료됐지만 국내 지진(TP=3) 자료가 조회되지 않았습니다. 기간과 자료 유형을 확인해 주세요.")
    st.stop()

# Summary metrics
kma_count = len(kma_domestic)
max_mag = data["규모"].max()
mean_mag = data["규모"].mean()
depth_mean = data["깊이_km"].mean()
monthly = data.set_index("발생시각(KST)").resample("MS").size()
peak_month = f"{monthly.idxmax():%Y년 %m월}" if not monthly.empty and monthly.max() > 0 else "자료 없음"
metric_cols = st.columns(5)
metric_cols[0].metric("조회 이벤트", f"{len(data):,}건")
metric_cols[1].metric("기상청 국내", f"{kma_count:,}건")
metric_cols[2].metric("최대 규모", f"M {max_mag:.1f}")
metric_cols[3].metric("평균 규모", f"M {mean_mag:.2f}")
metric_cols[4].metric("평균 깊이", f"{depth_mean:.1f} km" if pd.notna(depth_mean) else "자료 없음")
st.caption(f"조회 기간 {start_date:%Y-%m-%d} — {end_date:%Y-%m-%d}  |  월별 최다 발생 {peak_month}  |  국내 분석 기준: 기상청 TP=3")

# 4. Domestic and overseas source categories are shown separately.
if not overseas.empty:
    with st.expander(f"기상청 국외 지진정보 별도 확인 ({len(overseas):,}건)"):
        overseas_view = overseas[["발생시각(KST)", "규모", "발생위치", "위도", "경도"]].copy()
        overseas_view["발생시각(KST)"] = overseas_view["발생시각(KST)"].dt.strftime("%Y-%m-%d %H:%M:%S")
        st.dataframe(overseas_view.rename(columns={"발생위치": "발생 위치", "위도": "위도(°)", "경도": "경도(°)"}), use_container_width=True, hide_index=True)

# Tabs
map_tab, analysis_tab, list_tab, source_tab = st.tabs(["한반도 지진 지도", "발생 추이·지진인자 분석", "지진 정보 목록", "데이터 출처·방법론"])
with map_tab:
    left_space, map_col, detail_col = st.columns([0.06, 1.72, 1.0], gap="medium")
    with map_col:
        st.markdown('<div class="k-panel-title">한반도 지진 발생 지도</div>', unsafe_allow_html=True)
        st.caption("분석 범위: 32.0–40.5°N, 123.0–132.5°E · 지진 지점을 선택하면 상세 정보와 파형 분석을 확인할 수 있습니다.")
        map_df = data.copy()
        map_df["규모 표시"] = map_df["규모"].round(1)
        map_df["발생 시각(KST)"] = map_df["발생시각(KST)"].dt.strftime("%Y-%m-%d %H:%M:%S")
        fig = px.scatter_map(map_df, lat="위도", lon="경도", color="규모 표시", size=map_df["규모"].clip(lower=0.5),
            hover_name="발생위치", hover_data={"발생 시각(KST)": True, "출처": True, "깊이_km": True, "위도": ":.3f", "경도": ":.3f"},
            zoom=4.4, center={"lat": 36.2, "lon": 127.8}, map_style="carto-darkmatter", color_continuous_scale="Reds", size_max=22)
        fig.update_layout(height=590, margin=dict(l=0, r=0, t=0, b=0), paper_bgcolor="#000000", plot_bgcolor="#000000", font=dict(color="#ffffff"), coloraxis_colorbar=dict(title=dict(text="규모", font=dict(color="#fff")), tickfont=dict(color="#fff")))
        chart_event = st.plotly_chart(fig, use_container_width=True, key="korea_earthquake_map", on_select="rerun", selection_mode="points")

    selected_points = []
    try:
        selected_points = chart_event.selection.points
    except (AttributeError, TypeError):
        try:
            selected_points = chart_event.get("selection", {}).get("points", [])
        except AttributeError:
            selected_points = []
    if selected_points:
        point_index = selected_points[-1].get("point_index")
        if point_index is not None and 0 <= int(point_index) < len(map_df):
            st.session_state["selected_earthquake_id"] = str(map_df.iloc[int(point_index)]["id"])
    selected_id = st.session_state.get("selected_earthquake_id")
    selected_event = data[data["id"].astype(str) == str(selected_id)] if selected_id else pd.DataFrame()

    with detail_col:
        st.markdown('<div class="k-panel-title">선택한 지진 상세 정보</div>', unsafe_allow_html=True)
        if not selected_event.empty:
            selected_row = selected_event.iloc[0]
            selected_time = selected_row["발생시각(KST)"].strftime("%Y-%m-%d %H:%M:%S")
            selected_depth = f"{selected_row['깊이_km']:.1f} km" if pd.notna(selected_row["깊이_km"]) else "자료 없음"
            st.markdown(f"<div class='k-muted'>발생 위치</div><div class='location-title'>{selected_row['발생위치']}</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='k-divider'></div><div class='k-muted'>규모</div><div class='k-big-number'>M {selected_row['규모']:.1f}</div>", unsafe_allow_html=True)
            st.write(f"**발생 시각(KST)**  {selected_time}")
            st.write(f"**진원 깊이**  {selected_depth}")
            st.write(f"**위치**  {selected_row['위도']:.3f}° N, {selected_row['경도']:.3f}° E")
            st.write(f"**자료 출처**  {selected_row['출처']}")
            if pd.notna(selected_row.get("상세정보")) and str(selected_row.get("상세정보")).startswith("http"):
                st.link_button("원본 지진 정보", str(selected_row["상세정보"]))
            if st.button("선택 해제", key="clear_selected_earthquake"):
                st.session_state.pop("selected_earthquake_id", None)
                st.rerun()
        else:
            st.markdown('<div class="k-muted">지도에서 지진 발생 지점을 선택하면 상세 정보가 표시됩니다.</div>', unsafe_allow_html=True)
        st.markdown('<div class="k-divider"></div><div class="k-panel-title">분석 데이터</div>', unsafe_allow_html=True)
        st.write(f"**조회 이벤트**  {len(data):,}건")
        st.write(f"**기상청 국내 지진**  {kma_count:,}건")
        st.write(f"**자료 기간**  {start_date:%Y-%m-%d} ~ {end_date:%Y-%m-%d}")
        st.write("**분석 기준**  한반도 주변 좌표 범위")

    st.markdown("---")
    if not selected_event.empty:
        selected_row = selected_event.iloc[0]
        st.markdown("#### 지진파형 및 주파수 분석")
        st.caption("지도에서 선택한 지진의 실제 파형을 GEOFON과 EarthScope 공개 관측망에서 순차적으로 조회합니다.")
        event_key = str(selected_row["id"])
        prior_status = st.session_state.setdefault("waveform_status", {}).get(event_key)
        if prior_status == "unavailable":
            st.warning("이 지진은 이전 조회에서 공개 파형 자료를 찾지 못했습니다. 다른 이벤트를 선택하거나 나중에 다시 시도해 주세요.")
        elif prior_status == "available":
            st.success("이 지진의 파형 자료가 확인된 적이 있습니다. 아래에서 다시 조회합니다.")
        else:
            st.info("파형 자료 제공 여부를 아직 확인하지 않았습니다. 자동으로 조회합니다.")
        try:
            from obspy.clients.fdsn import Client
            from obspy import UTCDateTime
            obspy_ready = True
        except Exception:
            obspy_ready = False

        if not obspy_ready:
            st.error("지진파 분석 라이브러리(ObsPy)를 불러오지 못했습니다. requirements.txt의 설치 상태를 확인해 주세요.")
        elif data.empty:
            st.warning("선택할 지진 이벤트가 없습니다. 조회 기간이나 데이터 출처 설정을 확인해 주세요.")
        else:
            @st.cache_data(ttl=1800, show_spinner=False)
            def get_event_waveform(event_time_iso, event_lat, event_lon):
                """Search multiple public FDSN archives for a real waveform."""
                from obspy.clients.fdsn import Client
                from obspy import UTCDateTime

                event_time = UTCDateTime(event_time_iso)
                start = event_time - 120
                end = event_time + 600
                providers = [
                    ("GEOFON", "https://geofon.gfz.de"),
                    ("EarthScope", "https://service.earthscope.org"),
                ]
                provider_errors = []
                total_candidates = 0

                for provider_name, base_url in providers:
                    try:
                        client = Client(base_url, timeout=25)
                        inventory = client.get_stations(
                            latitude=float(event_lat),
                            longitude=float(event_lon),
                            minradius=0.0,
                            maxradius=12.0,
                            starttime=start,
                            endtime=end,
                            channel="BH?,HH?,EH?",
                            level="channel",
                            includerestricted=False,
                        )
                    except Exception as exc:
                        provider_errors.append(f"{provider_name} 관측소 검색: {type(exc).__name__}")
                        continue

                    candidates = []
                    for net in inventory:
                        for sta in net:
                            try:
                                lat_scale = max(0.25, np.cos(np.radians(event_lat)))
                                distance = (
                                    (float(sta.latitude) - float(event_lat)) ** 2
                                    + ((float(sta.longitude) - float(event_lon)) * lat_scale) ** 2
                                ) ** 0.5
                                for cha in sta:
                                    priority = 0 if cha.code.endswith("Z") else 1
                                    candidates.append((
                                        distance, priority, net.code, sta.code,
                                        cha.location_code or "", cha.code,
                                        float(sta.latitude), float(sta.longitude)
                                    ))
                            except Exception:
                                continue

                    candidates.sort(key=lambda x: (x[0], x[1]))
                    total_candidates += len(candidates)

                    tried_stations = set()
                    for item in candidates[:60]:
                        _, _, network, station, location, channel, st_lat, st_lon = item
                        # 한 관측소에서 Z(수직)와 N/E(수평) 성분을 함께 받아 P/S 후보를 비교
                        station_key = (network, station, location, channel[:2])
                        if station_key in tried_stations:
                            continue
                        tried_stations.add(station_key)
                        try:
                            stream = client.get_waveforms(
                                network, station, location, channel[:2] + "?", start, end
                            )
                            if len(stream) == 0:
                                continue
                            stream.merge(method=1, fill_value="interpolate")
                            components = {}
                            for trace in stream:
                                arr = np.asarray(trace.data, dtype=np.float64)
                                if arr.size < 64 or not np.isfinite(arr).all():
                                    continue
                                comp = str(trace.stats.channel)[-1:].upper()
                                if comp not in {"Z", "N", "E"}:
                                    continue
                                delta = float(trace.stats.delta)
                                stride = max(1, int(np.ceil(arr.size / 120000)))
                                arr = arr[::stride]
                                delta *= stride
                                components[comp] = {
                                    "channel": trace.stats.channel,
                                    "start": trace.stats.starttime.isoformat(),
                                    "delta": delta,
                                    "samples": arr.tolist(),
                                    "sampling_rate": float(trace.stats.sampling_rate) / stride,
                                }
                            if "Z" in components:
                                return {
                                    "provider": provider_name,
                                    "network": network,
                                    "station": station,
                                    "channel": components["Z"]["channel"],
                                    "location": location or "--",
                                    "latitude": st_lat,
                                    "longitude": st_lon,
                                    "components": components,
                                    "tried": len(candidates),
                                }, None
                        except Exception as exc:
                            provider_errors.append(
                                f"{provider_name} {network}.{station}.{location}.{channel}: "
                                f"{type(exc).__name__}"
                            )
                            continue

                detail = "; ".join(provider_errors[-4:])
                if total_candidates == 0:
                    return None, (
                        "GEOFON과 EarthScope에서 해당 지진 주변의 사용 가능한 관측소를 찾지 못했습니다. "
                        + (f"조회 정보: {detail}" if detail else "")
                    )
                return None, (
                    f"두 공개 데이터센터에서 관측소 채널 {total_candidates}개를 확인했지만 "
                    "요청 시간대의 실제 파형 데이터는 내려받지 못했습니다. "
                    "해당 지진의 파형이 공개 아카이브에 없을 수 있습니다. "
                    + (f"조회 정보: {detail}" if detail else "")
                )

            selected_event = selected_row
            event_utc = pd.Timestamp(selected_event["발생시각_UTC"]).tz_convert("UTC")
            event_time_iso = event_utc.to_pydatetime().isoformat()

            try:
                with st.spinner("선택한 지진의 파형을 GEOFON과 EarthScope에서 실제 파형을 검색하고 있습니다..."):
                    result, error_message = get_event_waveform(
                        event_time_iso, float(selected_event["위도"]), float(selected_event["경도"])
                    )
                if result is None:
                    st.session_state.setdefault("waveform_status", {})[event_key] = "unavailable"
                    st.warning("공개 파형 자료 없음 · " + error_message)
                else:
                    st.session_state.setdefault("waveform_status", {})[event_key] = "available"
                    st.success("실제 파형 자료를 확인했습니다.")
                    components = result["components"]
                    zcomp = components["Z"]
                    arr = np.asarray(zcomp["samples"], dtype=float)
                    delta = float(zcomp["delta"])
                    z_start = UTCDateTime(zcomp["start"])
                    event_origin = UTCDateTime(event_time_iso)
                    times = np.asarray([float(z_start + i * delta - event_origin) for i in range(arr.size)])
                    station_text = f"{result['provider']} · {result['network']}.{result['station']} · {result['channel']}"
                    component_names = ", ".join(sorted(components.keys()))
                    st.caption(f"자동 선택 관측소: {station_text} · 관측소 좌표 {result['latitude']:.3f}°, {result['longitude']:.3f}° · 확보 성분: {component_names}")

                    # STA/LTA 기반 후보 탐지. 확정 판독이 아닌 자동 추정값으로 표시.
                    from obspy.signal.trigger import classic_sta_lta, trigger_onset
                    def first_trigger(component, after_seconds=0.0):
                        values = np.asarray(component["samples"], dtype=float)
                        sr = float(component["sampling_rate"])
                        if values.size < max(100, int(sr * 5)) or sr <= 0:
                            return None
                        values = values - np.nanmean(values)
                        # 과도한 저주파 드리프트를 줄이고 탐지 안정성을 높임
                        try:
                            from obspy.signal.filter import bandpass
                            high = min(15.0, sr * 0.40)
                            low = min(0.8, high * 0.25)
                            if high > low and high < sr / 2:
                                values = bandpass(values, low, high, sr, corners=2, zerophase=True)
                        except Exception:
                            pass
                        nsta = max(1, int(0.5 * sr))
                        nlta = max(nsta + 1, int(5.0 * sr))
                        if values.size <= nlta + 10:
                            return None
                        cft = classic_sta_lta(values, nsta, nlta)
                        triggers = trigger_onset(cft, 3.5, 1.3)
                        trace_start = UTCDateTime(component["start"])
                        for onset, _ in triggers:
                            arrival = float(trace_start + onset / sr - event_origin)
                            if arrival >= after_seconds and arrival <= 300:
                                return arrival
                        return None

                    p_candidate = first_trigger(zcomp, 0.0)
                    horizontal_candidates = []
                    for comp_name in ("N", "E"):
                        if comp_name in components:
                            candidate = first_trigger(components[comp_name], (p_candidate + 0.5) if p_candidate is not None else 1.0)
                            if candidate is not None:
                                horizontal_candidates.append(candidate)
                    s_candidate = min(horizontal_candidates) if horizontal_candidates else None

                    wave_tab, fft_tab, spec_tab, station_tab = st.tabs(["지진파형", "주파수 분석 (FFT)", "스펙트로그램", "관측소 정보"])
                    waveform_fig = go.Figure()
                    waveform_fig.add_trace(go.Scatter(x=times, y=arr, mode="lines", name="수직 성분(Z)", line=dict(width=0.9, color="#ffffff")))
                    if p_candidate is not None:
                        waveform_fig.add_vline(x=p_candidate, line_dash="dash", line_color="#54c878", annotation_text=f"P파 후보 {p_candidate:.2f}s", annotation_position="top")
                    if s_candidate is not None:
                        waveform_fig.add_vline(x=s_candidate, line_dash="dash", line_color="#e45b55", annotation_text=f"S파 후보 {s_candidate:.2f}s", annotation_position="bottom")
                    waveform_fig.add_vline(x=0, line_dash="dot", line_color="#777777", annotation_text="진원 시각", annotation_position="top left")
                    waveform_fig.update_layout(template="plotly_dark", height=410, title="관측 지진파형 · 수직 성분(Z)", xaxis_title="진원 시각 기준 경과 시간 (초)", yaxis_title="진폭 (원시 counts)", margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#000000", plot_bgcolor="#000000")
                    with wave_tab:
                        st.plotly_chart(waveform_fig, use_container_width=True)
                        ps1, ps2, ps3 = st.columns(3)
                        ps1.metric("P파 도착 후보", f"+{p_candidate:.2f}초" if p_candidate is not None else "미검출")
                        ps2.metric("S파 도착 후보", f"+{s_candidate:.2f}초" if s_candidate is not None else "미검출")
                        ps3.metric("P-S 시간차", f"{s_candidate - p_candidate:.2f}초" if p_candidate is not None and s_candidate is not None and s_candidate > p_candidate else "계산 불가")
                        if p_candidate is None or s_candidate is None or s_candidate <= p_candidate:
                            st.warning("P파 또는 S파 후보가 검출되지 않았습니다. 자동 탐지 결과는 확정 판독이 아닙니다.")
                    demeaned = arr - np.mean(arr)
                    windowed = demeaned * np.hanning(arr.size)
                    spectrum = np.abs(np.fft.rfft(windowed))
                    frequencies = np.fft.rfftfreq(arr.size, d=delta)
                    with fft_tab:
                        if spectrum.size > 1:
                            spectrum[0] = 0
                            freq_fig = go.Figure(go.Scatter(x=frequencies[1:], y=spectrum[1:], mode="lines", name="FFT", line=dict(width=1, color="#ffffff")))
                            freq_fig.update_layout(template="plotly_dark", height=410, title="주파수 스펙트럼 (FFT)", xaxis_title="주파수 (Hz)", yaxis_title="스펙트럼 진폭 (상대값)", margin=dict(l=20, r=20, t=50, b=20), paper_bgcolor="#000000", plot_bgcolor="#000000")
                            st.plotly_chart(freq_fig, use_container_width=True)
                    with spec_tab:
                        from scipy.signal import spectrogram
                        fs = 1.0 / delta
                        spec_f, spec_t, spec_power = spectrogram(arr, fs=fs, nperseg=min(256, max(64, arr.size // 8)), noverlap=None)
                        spec_fig = go.Figure(go.Heatmap(x=spec_t + float(times[0]), y=spec_f, z=10 * np.log10(spec_power + 1e-12), colorscale="Viridis", colorbar=dict(title="dB")))
                        spec_fig.update_layout(template="plotly_dark", height=410, title="시간-주파수 스펙트로그램", xaxis_title="진원 시각 기준 경과 시간 (초)", yaxis_title="주파수 (Hz)", paper_bgcolor="#000000", plot_bgcolor="#000000", margin=dict(l=20, r=20, t=50, b=20))
                        st.plotly_chart(spec_fig, use_container_width=True)
                    with station_tab:
                        station_info = pd.DataFrame([
                            ["데이터 제공처", result["provider"]], ["관측망 코드", result["network"]], ["관측소 코드", result["station"]],
                            ["관측소 위치", f"{result['latitude']:.4f}°, {result['longitude']:.4f}°"], ["채널", result["channel"]],
                            ["확보 성분", component_names], ["샘플링 주파수", f"{1/delta:.2f} Hz"], ["샘플 수", f"{arr.size:,}"]
                        ], columns=["항목", "값"])
                        st.dataframe(station_info, use_container_width=True, hide_index=True)
                    st.caption("분석 방법: 수직 성분의 STA/LTA 탐지로 P파 후보를, 수평 성분(N/E)의 STA/LTA 탐지로 S파 후보를 추정합니다. 자동 후보는 확정 판독이 아니며, 장비 응답 보정 전 원시 counts를 사용합니다.")
            except Exception as exc:
                st.error(f"공개 지진파형 조회 중 오류가 발생했습니다: {type(exc).__name__}: {exc}")
    else:
        st.info("지도에서 지진 발생 지점을 선택하면 실제 파형과 P·S파 도착 후보 분석이 표시됩니다.")

    st.markdown("#### 최근 지진 정보")
    recent = data.sort_values("발생시각(KST)", ascending=False).head(8)
    for _, row in recent.iterrows():
        time_text = row["발생시각(KST)"].strftime("%Y년 %m월 %d일 %H:%M:%S")
        depth_text = f"{row['깊이_km']:.1f} km" if pd.notna(row["깊이_km"]) else "미제공"
        st.markdown(f'''<div class="event-card"><div style="display:flex;justify-content:space-between;align-items:center;gap:12px;"><span style="font-size:0.82rem;color:#bdbdbd;">{time_text} · {row['출처']}</span><strong style="color:#ffffff;background:#222222;padding:4px 9px;border-radius:8px;">규모 M {row['규모']:.1f}</strong></div><div class="location-title">{row['발생위치']}</div><div class="muted">진원 깊이: {depth_text}　|　위도 {row['위도']:.3f}°　경도 {row['경도']:.3f}°</div></div>''', unsafe_allow_html=True)

with analysis_tab:
    st.subheader("발생 추이 및 지진인자 분석")
    col_a, col_b = st.columns(2)
    with col_a:
        f1 = px.histogram(data, x="규모", nbins=20, title="규모별 지진 발생 분포", template="plotly_dark")
        f1.update_layout(height=340, paper_bgcolor="#000000", plot_bgcolor="#000000", font=dict(color="#ffffff", size=13), xaxis_title="규모", yaxis_title="발생 건수", xaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", zeroline=True, zerolinecolor="#777777", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")), yaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", zeroline=True, zerolinecolor="#777777", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")))
        f1.update_traces(marker_line_color="#ffffff", marker_line_width=0.8)
        st.plotly_chart(f1, use_container_width=True)
    with col_b:
        depth = data.dropna(subset=["깊이_km"])
        if not depth.empty:
            f2 = px.scatter(depth, x="규모", y="깊이_km", color="출처", hover_name="발생위치", title="규모와 진원 깊이의 관계", template="plotly_dark")
            f2.update_layout(height=340, paper_bgcolor="#000000", plot_bgcolor="#000000", font=dict(color="#ffffff", size=13), xaxis_title="규모", yaxis_title="진원 깊이(km)", xaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")), yaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")))
            f2.update_traces(marker=dict(line=dict(color="#ffffff", width=0.8), size=9))
            st.plotly_chart(f2, use_container_width=True)
        else:
            st.info("현재 조회된 자료에는 진원 깊이 값이 없습니다. 기상청 지진목록의 기본 응답에는 깊이 항목이 포함되지 않을 수 있습니다.")
    monthly_df = data.set_index("발생시각(KST)").resample("MS").size().rename("발생 건수").reset_index()
    f3 = px.line(monthly_df, x="발생시각(KST)", y="발생 건수", markers=True, title="월별 지진 발생 건수", template="plotly_dark")
    f3.update_layout(height=350, paper_bgcolor="#000000", plot_bgcolor="#000000", font=dict(color="#ffffff", size=13), xaxis_title="발생 월", yaxis_title="발생 건수", xaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")), yaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", zeroline=True, zerolinecolor="#777777", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")))
    f3.update_traces(line=dict(color="#6ea8ff", width=2.5), marker=dict(color="#ffffff", size=7, line=dict(color="#6ea8ff", width=1.5)))
    st.plotly_chart(f3, use_container_width=True)
    yearly_df = data.set_index("발생시각(KST)").resample("YS").size().rename("발생 건수").reset_index()
    f4 = px.bar(yearly_df, x="발생시각(KST)", y="발생 건수", title="연도별 지진 발생 건수", template="plotly_dark")
    f4.update_layout(height=330, paper_bgcolor="#000000", plot_bgcolor="#000000", font=dict(color="#ffffff", size=13), xaxis_title="연도", yaxis_title="발생 건수", xaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")), yaxis=dict(showline=True, linecolor="#bdbdbd", linewidth=1, mirror=True, showgrid=True, gridcolor="#343434", zeroline=True, zerolinecolor="#777777", tickfont=dict(color="#ffffff"), title_font=dict(color="#ffffff")))
    f4.update_traces(marker_line_color="#ffffff", marker_line_width=0.8)
    st.plotly_chart(f4, use_container_width=True)
    st.markdown("#### 기술통계")
    stats = data[["규모", "깊이_km", "위도", "경도"]].describe().T
    stats.index = ["규모", "진원 깊이(km)", "위도(°)", "경도(°)"]
    st.dataframe(stats.round(3), use_container_width=True)
    st.caption("관측된 이벤트의 기술통계이며 지진 발생 예측이나 공식 위험도 판정이 아닙니다.")


with list_tab:
    st.subheader("조회된 한반도 지진 데이터")
    view = data.copy()
    view["발생 시각(KST)"] = view["발생시각(KST)"].dt.strftime("%Y-%m-%d %H:%M:%S")
    view = view[["발생 시각(KST)", "출처", "규모", "깊이_km", "위도", "경도", "발생위치"]].rename(columns={"깊이_km": "진원 깊이(km)", "위도": "위도(°)", "경도": "경도(°)", "발생위치": "발생 위치"})
    view = view.sort_values("발생 시각(KST)", ascending=False)
    st.dataframe(view, use_container_width=True, height=480, hide_index=True)
    st.download_button("CSV 다운로드", view.to_csv(index=False).encode("utf-8-sig"), "k_seismic_korea.csv", "text/csv")

with source_tab:
    st.subheader("데이터 출처 및 해석 시 유의사항")
    st.markdown("""
**1. 기상청(KMA) 지진목록**
- 기상청 API허브 `eqk_list.php`를 사용하며 연도별로 나누어 조회합니다.
- `TP=3`은 국내 지진통보, `TP=2`는 국외 지진정보로 구분해 별도 표시합니다.
- `TM_EQK.MSC`는 발생 시각과 초 미만 값을 포함하는 단일 필드로 파싱합니다.
- 화면의 발생 시각은 한국 표준시(KST)입니다.

**2. USGS 보조자료**
- USGS FDSN Event Web Service에서 한반도 주변 좌표 범위만 조회합니다.
- USGS 자료는 기상청 국내 지진목록을 대체하지 않으며, 출처별 집계는 구분해서 해석해야 합니다.

**3. 조회 및 데이터 처리**
- 조회 기간은 최대 5년으로 제한합니다.
- 조회 시작일 00:00부터 종료일 23:59까지 포함합니다.
- 기상청 인증키는 앱 관리자가 Streamlit Secrets에 등록하며 방문자에게 입력란을 노출하지 않습니다.
- 한반도 주변 범위는 위도 32.0–40.5°N, 경도 123.0–132.5°E의 분석용 사각 범위입니다.
- 조회 실패는 지진 발생 건수 0건과 구분해 안내합니다.

**공식 문서**
- 기상청 지진/화산 API: https://apihub.kma.go.kr/apiList.do?seqApi=7
- USGS FDSN Event API: https://earthquake.usgs.gov/fdsnws/event/1/

이 앱은 교육·연구용 데이터 시각화 도구이며 지진 예측이나 공식 재난 경보 시스템이 아닙니다.
""")
    source_counts = data.groupby("출처").size().rename("조회 건수").reset_index()
    st.dataframe(source_counts, use_container_width=True, hide_index=True)
    st.caption(f"마지막 조회 실행: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} (앱 서버 기준)")

st.markdown("---")
st.caption("K-SEISMIC · 한반도 지진 분석 프로토타입 · 공식 경보/예측 목적이 아님")
