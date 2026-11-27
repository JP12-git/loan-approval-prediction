"""
Loan Approval Intelligence | Streamlit dashboard for the Decision Tree loan classifier.

Model artifacts (loaded as saved, never retrained):
    pipeline.pkl         -> fitted ColumnTransformer (imputing + one-hot encoding)
    decision_tree.pkl    -> fitted DecisionTreeClassifier (trained on the preprocessor's output)
    The two are chained at start-up:  Pipeline([("Preprocessing", pipeline.pkl), ("Model", decision_tree.pkl)])
Dataset:
    loan_risk_prediction_dataset.csv

Note: the pickles were saved with scikit-learn 1.7.2. Newer versions are handled by a small compatibility
patch (see repair_pickle_compatibility); if loading still fails the app explains why on the Loan Decision page.

Run:  streamlit run app.py
"""
import html
import inspect
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="Loan Approval Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ============================================================
# CONSTANTS: FILES, FEATURES, COLOURS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "loan_risk_prediction_dataset.csv"
PREPROCESSOR_PATH = BASE_DIR / "pipeline.pkl"
MODEL_PATH = BASE_DIR / "decision_tree.pkl"

REQUIRED_FILES = [
    (DATA_PATH, "Dataset (CSV)"),
    (PREPROCESSOR_PATH, "Preprocessing pipeline (imputing + one-hot encoding)"),
    (MODEL_PATH, "Trained Decision Tree classifier"),
]

AUTHOR = "Prerak Jasani"

TARGET = "Loan Status"
POSITIVE, NEGATIVE = "Approved", "Rejected"
DROP_COLUMNS = ["YearsExperience"]            # dropped in the notebook before training
NUMERIC_FEATURES = ["Age", "Income", "LoanAmount", "CreditScore"]
CATEGORICAL_FEATURES = ["Gender", "Education", "City", "EmploymentType"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES   # overridden by the preprocessor's own column list when it loads
NOT_SPECIFIED = "Not specified"               # maps to a missing Education value (the pipeline imputes it)

# Evaluation split used in the notebook: train_test_split(test_size=0.2, random_state=98), not stratified
TEST_SIZE, SPLIT_SEED = 0.2, 98

LABELS = {
    "Age": "Age", "Income": "Annual income", "LoanAmount": "Loan amount", "CreditScore": "Credit score",
    "Gender": "Gender", "Education": "Education", "City": "City", "EmploymentType": "Employment type",
}

# Palette: deep ledger green, ivory text, brass accent. Approved / rejected keep fixed semantic colours.
BG, PANEL = "#0A1310", "#11201B"
BRASS, IVORY, MUTED = "#D8B56D", "#F3EFE4", "#9BB0A5"
OK, BAD, SLATE = "#4FD1A1", "#EE7B72", "#86A5D1"
GRID = "rgba(176,214,196,.11)"
FONT_BODY = "Manrope, Segoe UI, sans-serif"
STATUS_COLORS = {POSITIVE: OK, NEGATIVE: BAD}

# Slider metadata. `limits` are fixed (min, max); Income has none, so its range comes from the training data.
SLIDERS = {
    "Income": dict(label="Annual income", unit="$", step=500, fmt="$%d",
                   help="Applicant's yearly income in US dollars."),
    "LoanAmount": dict(label="Loan amount", unit="$", step=250, fmt="$%d", limits=(1000, 100000),
                       help="Amount the applicant is requesting ($1,000 to $100,000)."),
    "CreditScore": dict(label="Credit score", unit="", step=1, fmt="%d", limits=(100, 1000),
                        help="Credit score (100 to 1,000)."),
    "Age": dict(label="Age", unit="years", step=1, fmt="%d years", limits=(16, 70),
                help="Applicant's age in years (16 to 70)."),
}
EDUCATION_ORDER = ["High School", "Bachelors", "Masters", "PhD"]

# ------------------------------------------------------------
# RESULTS TAKEN FROM Loan_Approval_Prediction.ipynb  (source of truth)
# Not computed here: copied from the notebook's saved outputs.
#   * model comparison -> cell 12 (accuracy on the shared 995-row test split)
#   * Decision Tree    -> cell 15 (train / test score, 5-fold CV, confusion matrix)
# NOTE: in the notebook's cell 12 the Random Forest and Logistic Regression rows are labelled the
# wrong way round (the prediction lists are passed in a different order than the names). Re-running
# both models gives Random Forest = 97.49% and Logistic Regression = 89.95%, used below.
# ------------------------------------------------------------
NOTEBOOK_COMPARISON = {
    "Decision Tree": 0.9748743718592965,
    "Random Forest": 0.9748743718592965,
    "Support Vector Machine": 0.919598,
    "K-Nearest Neighbors": 0.904523,
    "Logistic Regression": 0.899497,
}
SELECTED_MODEL = "Decision Tree"
NOTEBOOK_DT = {
    "train_accuracy": 0.9708322856424441, "test_accuracy": 0.9748743718592965,
    "cv_scores": [0.96356784, 0.96231156, 0.95974843, 0.96855346, 0.95849057],
    "cv_mean": 0.9625343699630227, "test_samples": 995, "max_depth": 5,
}

# ============================================================
# GLOBAL STYLING (single stylesheet)
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500..700&family=Manrope:wght@400;500;600;700;800&display=swap');
:root{color-scheme:dark;--bg:#0A1310;--panel:rgba(17,32,27,.78);--solid:#11201B;--head:#18302A;--line:rgba(176,214,196,.14);
--brass:#D8B56D;--brass2:#B98E43;--ok:#4FD1A1;--bad:#EE7B72;--slate:#86A5D1;--text:#F3EFE4;--muted:#9BB0A5;}

/* ---------- base ---------- */
.stApp{color:var(--text);
background:radial-gradient(ellipse at 6% 0%,rgba(216,181,109,.10),transparent 38%),
radial-gradient(ellipse at 96% 10%,rgba(79,209,161,.08),transparent 34%),
linear-gradient(160deg,#0A1310 0%,#0C1815 60%,#0A1411 100%);}
.block-container{max-width:1380px;padding-top:1.4rem;padding-bottom:2.5rem;animation:pageIn .7s ease both;}
#MainMenu,footer,[data-testid="stToolbar"],[data-testid="stDecoration"],[data-testid="stHeader"],[data-testid="stStatusWidget"]{visibility:hidden;display:none;}
hr{border-color:var(--line);}

/* ---------- typography: Manrope for text, Fraunces for display (icon fonts and code excluded) ---------- */
html{font-size:16px;}
:where(.stApp *:not([data-testid="stIconMaterial"]):not([class*="material" i]):not(code):not(pre):not(kbd)){font-family:'Manrope','Segoe UI',system-ui,sans-serif !important;}
.stApp :is(h1,h2,h3,h4),.stApp :is(h1,h2,h3,h4) *,.stApp .m-value,.stApp .ring-num,.stApp .verdict-word,.stApp .insight .big,.stApp .hero h1{
font-family:'Fraunces',Georgia,serif !important;}
.stApp :is(h1,h2,h3,h4){color:var(--text) !important;font-weight:600 !important;letter-spacing:-.01em;}
.stApp h1{font-size:2.2rem !important;} .stApp h3{font-size:1.45rem !important;} .stApp h4{font-size:1.15rem !important;}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li{color:var(--text);line-height:1.6;}
[data-testid="stWidgetLabel"] p,label{color:var(--text) !important;font-weight:600;}
[data-testid="stCaptionContainer"],.stCaption{color:var(--muted) !important;}
.sec-title{font-weight:700;font-size:1rem;margin:.2rem 0 .6rem;color:var(--text);}
.muted{color:var(--muted);font-size:.9rem;}

/* ---------- navigation (st.radio styled as pills) ---------- */
div[role="radiogroup"]{gap:8px;flex-wrap:wrap;}
div[role="radiogroup"]>label{background:rgba(17,32,27,.85);border:1px solid var(--line);border-radius:999px;padding:7px 20px;margin:0;
transition:border-color .18s ease,background .18s ease;cursor:pointer;}
div[role="radiogroup"]>label>div:first-child{display:none;}
div[role="radiogroup"]>label:hover{border-color:var(--brass);}
div[role="radiogroup"]>label:has(input:checked){background:linear-gradient(100deg,rgba(216,181,109,.30),rgba(79,209,161,.22));
border-color:rgba(216,181,109,.65);box-shadow:0 0 18px rgba(216,181,109,.18);}
div[role="radiogroup"]>label p{font-weight:700;font-size:.9rem;}

/* ---------- hero ---------- */
.hero{position:relative;overflow:hidden;display:flex;align-items:center;justify-content:space-between;gap:28px;
border:1px solid rgba(216,181,109,.30);border-radius:22px;padding:30px 38px;margin:2px 0 18px;
background:linear-gradient(120deg,#10261F 0%,#153129 36%,#1A2D3B 70%,#10261F 100%);background-size:240% 240%;
animation:aurora 24s ease-in-out infinite;box-shadow:0 16px 44px rgba(0,0,0,.34),0 0 36px rgba(216,181,109,.07);}
.hero::after{content:"";position:absolute;inset:0;pointer-events:none;
background:linear-gradient(110deg,transparent 38%,rgba(255,255,255,.055) 50%,transparent 62%);animation:sheen 9s ease-in-out infinite;}
.hero-copy{position:relative;z-index:1;}
.hero h1{font-size:clamp(1.9rem,3.8vw,3rem) !important;margin:.55rem 0 .5rem !important;color:var(--text) !important;line-height:1.1;}
.hero p{color:#C9D6CE;max-width:640px;margin:0;line-height:1.6;}
.live-pill{display:inline-flex;align-items:center;gap:9px;border:1px solid rgba(79,209,161,.40);background:rgba(79,209,161,.10);
color:#BDEFD9;border-radius:999px;padding:5px 14px;font-size:.8rem;font-weight:700;}
.live-pill.off{border-color:rgba(238,123,114,.45);background:rgba(238,123,114,.10);color:#F7C4C0;}
.live-dot{width:8px;height:8px;border-radius:50%;background:var(--ok);animation:ping 2.2s ease-out infinite;}
.live-pill.off .live-dot{background:var(--bad);animation:none;}
.emblem{position:relative;z-index:1;width:176px;height:176px;flex:0 0 auto;filter:drop-shadow(0 0 22px rgba(216,181,109,.22));}
.orbit{transform-box:view-box;transform-origin:50% 50%;animation:spin 18s linear infinite;}
.orbit.o2{animation-duration:12s;animation-direction:reverse;}
.tick{stroke-dasharray:90;animation:drawTick 3.6s ease-in-out infinite;}

/* ---------- cards, panels, notices ---------- */
.card{background:linear-gradient(160deg,rgba(24,44,37,.92),rgba(15,28,23,.88));border:1px solid var(--line);border-radius:14px;
padding:16px 18px;box-shadow:0 8px 22px rgba(0,0,0,.18);min-height:96px;}
.m-label{color:var(--muted);font-size:.82rem;font-weight:600;}
.m-value{font-size:1.8rem;font-weight:600;margin-top:4px;color:var(--text);}
.m-note{color:#87A096;font-size:.8rem;margin-top:2px;}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:16px;padding:16px 20px;line-height:1.6;}
.panel h3{margin:0 0 .5rem !important;}
.notice{border:1px solid var(--line);border-left:3px solid var(--slate);border-radius:12px;padding:12px 16px;margin:10px 0;
background:rgba(17,32,27,.72);line-height:1.55;font-size:.92rem;color:var(--text);}
.notice.warn{border-left-color:var(--brass);} .notice.error{border-left-color:var(--bad);} .notice.ok{border-left-color:var(--ok);}
.insight{display:flex;gap:16px;align-items:baseline;padding:12px 18px;border:1px solid var(--line);border-radius:12px;background:var(--panel);margin-bottom:10px;}
.insight .big{font-size:1.7rem;font-weight:600;color:var(--brass);min-width:92px;}
.insight .txt{color:var(--text);line-height:1.5;font-size:.94rem;}
.badge{display:inline-flex;align-items:center;gap:6px;border-radius:999px;padding:6px 14px;font-weight:700;font-size:.86rem;margin:0 8px 8px 0;border:1px solid;}

/* ---------- decision result ---------- */
.result{position:relative;border-radius:22px;padding:24px 22px 26px;text-align:center;border:1px solid var(--vc);
background:linear-gradient(160deg,rgba(22,46,38,.96),rgba(13,26,22,.96));animation:breathe 5s ease-in-out infinite;}
.verdict-word{font-size:2.3rem;font-weight:600;margin:2px 0 4px;}
.ring{width:210px;height:210px;display:block;margin:0 auto;}
.ring-arc{animation:ringDraw 1.5s cubic-bezier(.2,.8,.2,1) both;}
.ring-num{font-size:34px;font-weight:600;fill:#F3EFE4;}
.ring-sub{font-size:11.5px;fill:#9BB0A5;font-weight:600;}
.in-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:6px 0 10px;}
.in-chip{background:rgba(17,32,27,.85);border:1px solid var(--line);border-radius:10px;padding:10px 14px;}
.in-chip .k{color:var(--muted);font-size:.74rem;font-weight:600;}
.in-chip .v{font-weight:700;font-size:1.04rem;color:var(--brass);margin-top:2px;}

/* ---------- tables ---------- */
.tbl-wrap{width:100%;overflow:auto;border:1px solid var(--line);border-radius:14px;background:var(--solid);margin-bottom:10px;}
.tbl{border-collapse:collapse;width:100%;font-size:.84rem;}
.tbl th{position:sticky;top:0;background:var(--head);color:#E4ECE6;text-align:left;font-weight:700;padding:11px 12px;white-space:nowrap;z-index:1;}
.tbl td{padding:10px 12px;border-top:1px solid rgba(176,214,196,.09);color:var(--text);white-space:nowrap;}
.tbl td.num{color:#EBD39E;text-align:right;font-variant-numeric:tabular-nums;}
.tbl th.r{text-align:right;}
.tbl tbody tr:hover td{background:rgba(216,181,109,.05);}
.tbl tr.avg td{background:rgba(216,181,109,.07);font-weight:700;}
.report-table td.metric{text-align:center;font-weight:700;font-variant-numeric:tabular-nums;}

/* ---------- about / pipeline ---------- */
.kv{display:grid;grid-template-columns:150px 1fr;gap:8px 12px;font-size:.92rem;}
.kv .k{color:var(--muted);} .kv .v{font-weight:600;}
.pipe{position:relative;display:flex;flex-direction:column;gap:12px;}
.step{position:relative;display:flex;gap:14px;align-items:flex-start;background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:13px 16px;}
.step:not(:last-child)::after{content:"";position:absolute;left:30px;bottom:-13px;width:2px;height:13px;background:rgba(216,181,109,.40);}
.step .n{flex:0 0 32px;height:32px;border-radius:50%;display:flex;align-items:center;justify-content:center;font-weight:800;color:#1B1406;
background:linear-gradient(135deg,#F0D9A0,#B98E43);}
.step b{display:block;} .step span{display:block;color:var(--muted);font-size:.87rem;margin-top:2px;}
.reason-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:12px 0;}
.reason-grid .card{min-height:0;}
.reason-grid .card h4{margin:.2rem 0 .4rem !important;font-size:1.08rem !important;color:var(--brass) !important;}
.reason-grid .card p{margin:0;color:var(--muted);font-size:.93rem;line-height:1.55;}
.foot{text-align:center;color:#86A096;font-size:.84rem;line-height:1.8;padding:10px 0 4px;}
.foot b{color:#D3DDD6;font-weight:700;}

/* ---------- widgets ---------- */
.stButton>button,.stDownloadButton>button{position:relative;overflow:hidden;border-radius:12px;padding:.72rem 1.2rem;font-weight:800;transition:transform .18s ease,box-shadow .18s ease,border-color .18s ease;}
.stButton>button{background:linear-gradient(100deg,#E3C57F,#B98E43);border:1px solid rgba(255,236,190,.45);animation:btnPulse 3.4s ease-in-out infinite;}
.stButton>button *{color:#17110A !important;}
.stButton>button::after{content:"";position:absolute;inset:0;pointer-events:none;
background:linear-gradient(110deg,transparent 35%,rgba(255,255,255,.35) 50%,transparent 65%);animation:sheen 5s ease-in-out infinite;}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 8px 22px rgba(216,181,109,.28);border-color:#FFE9B5;}
.stDownloadButton>button{background:transparent;border:1px solid rgba(216,181,109,.55);}
.stDownloadButton>button *{color:var(--brass) !important;}
.stDownloadButton>button:hover{transform:translateY(-1px);background:rgba(216,181,109,.10);}
div[data-baseweb="select"]>div{background:rgba(15,28,23,.92);border-color:rgba(176,214,196,.25);border-radius:10px;}
div[data-baseweb="select"] *{color:var(--text);}
[data-baseweb="popover"] [role="listbox"]{background:#11201B;}
[data-baseweb="popover"] li{color:#F3EFE4;}
span[data-baseweb="tag"]{background:rgba(216,181,109,.22);}
div[data-baseweb="slider"] div[style*="linear-gradient"]{background:linear-gradient(90deg,#B98E43,#E3C57F) !important;}
div[data-baseweb="slider"] [role="slider"]{background:#E3C57F !important;border:2px solid #0A1310 !important;box-shadow:0 0 0 3px rgba(216,181,109,.28) !important;}
[data-testid="stSliderThumbValue"]{color:#E3C57F !important;font-weight:800;}
[data-testid="stSliderTickBarMin"],[data-testid="stSliderTickBarMax"]{color:var(--muted) !important;}
div[data-testid="stPlotlyChart"]{background:rgba(17,32,27,.62);border:1px solid rgba(176,214,196,.12);border-radius:16px;padding:6px;}
[data-testid="stExpander"] details{background:var(--panel);border:1px solid var(--line);border-radius:14px;}
[data-testid="stExpander"] summary,[data-testid="stExpander"] summary *{color:var(--text) !important;}

/* ---------- motion ---------- */
@keyframes pageIn{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes aurora{0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes sheen{from{transform:translateX(-130%)}to{transform:translateX(230%)}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes ping{0%{box-shadow:0 0 0 0 rgba(79,209,161,.55)}80%,100%{box-shadow:0 0 0 9px rgba(79,209,161,0)}}
@keyframes drawTick{0%{stroke-dashoffset:90}45%,80%{stroke-dashoffset:0}100%{stroke-dashoffset:-90}}
@keyframes ringDraw{from{stroke-dashoffset:var(--c)}}
@keyframes breathe{0%,100%{box-shadow:0 0 0 1px var(--vg),0 14px 34px rgba(0,0,0,.36),0 0 22px var(--vg)}
50%{box-shadow:0 0 0 1px var(--vg),0 14px 34px rgba(0,0,0,.36),0 0 48px var(--vg)}}
@keyframes btnPulse{0%,100%{box-shadow:0 0 0 0 rgba(216,181,109,.38)}50%{box-shadow:0 0 0 9px rgba(216,181,109,0)}}

@media (max-width:768px){.hero{padding:22px;} .emblem{display:none;} .kv{grid-template-columns:1fr;} .m-value{font-size:1.45rem;}}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none !important;transition:none !important;}}
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA + MODEL HELPERS
# ============================================================
@st.cache_data
def load_dataset():
    if not DATA_PATH.exists():
        return None
    return pd.read_csv(DATA_PATH)


def clean_dataset(raw):
    """Same cleaning as the notebook: keep LoanAmount > 0, drop YearsExperience."""
    return raw[raw["LoanAmount"] > 0].drop(columns=DROP_COLUMNS, errors="ignore")


def to_dense(array):
    return array.toarray() if hasattr(array, "toarray") else np.asarray(array)


@st.cache_data
def get_input_domain(clean):
    """Slider (min, max, default). Loan amount, credit score and age use the fixed `limits` from SLIDERS;
    income uses the training data's range (clipped at 0, because the raw data has a few negative incomes).
    The default is the training-data median, kept inside the range."""
    domain = {}
    for col, meta in SLIDERS.items():
        s = clean[col].dropna()
        lo, hi, med = float(s.min()), float(s.max()), float(s.median())
        if col == "Income":
            lo = max(lo, 0.0)
        if "limits" in meta:
            lo, hi = meta["limits"]
        step = meta["step"]
        lo = int(math.ceil(lo / step - 1e-9) * step)
        hi = int(math.floor(hi / step + 1e-9) * step)
        med = int(round(med / step) * step)
        domain[col] = (lo, hi, min(max(med, lo), hi))
    return domain


def repair_pickle_compatibility(obj):
    """Let a pipeline saved with an older scikit-learn run on a newer one.
    Newer releases read `SimpleImputer._fill_dtype`, which older pickles stored as `_fit_dtype`.
    Nothing is retrained and no learned value is changed; a missing attribute is copied across."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype") and hasattr(obj, "_fit_dtype"):
            obj._fill_dtype = obj._fit_dtype
    elif isinstance(obj, Pipeline):
        for _, step in obj.steps:
            repair_pickle_compatibility(step)
    elif isinstance(obj, ColumnTransformer):
        for _, step, _ in getattr(obj, "transformers_", obj.transformers):
            if not isinstance(step, str):
                repair_pickle_compatibility(step)


SMOKE_ROW = {"Age": 40, "Income": 50000, "LoanAmount": 20000, "CreditScore": 650, "Gender": "Male",
             "Education": "Bachelors", "City": "Chicago", "EmploymentType": "Salaried"}


@st.cache_resource
def load_model_artifacts():
    """Load the two pickles and chain them. Returns (pipeline, feature_cols, classes, problems)."""
    missing = [p.name for p, _ in REQUIRED_FILES[1:] if not p.exists()]
    if missing:
        return None, list(FEATURES), [POSITIVE, NEGATIVE], ["Missing file(s): " + ", ".join(missing)]

    import joblib
    from sklearn.pipeline import Pipeline
    problems, loaded = [], {}
    for key, path in (("pre", PREPROCESSOR_PATH), ("tree", MODEL_PATH)):
        try:
            loaded[key] = joblib.load(path)
        except ModuleNotFoundError as exc:
            problems.append(f"{path.name} needs a missing Python package: {exc.name}. Run: pip install {exc.name}")
        except Exception as exc:
            problems.append(f"Could not load {path.name}: {exc}")
    if problems:
        return None, list(FEATURES), [POSITIVE, NEGATIVE], problems

    feature_cols, classes = list(FEATURES), [POSITIVE, NEGATIVE]
    try:
        pre, tree = loaded["pre"], loaded["tree"]
        if not hasattr(pre, "transform") or not hasattr(tree, "predict_proba"):
            raise ValueError("pipeline.pkl must be a fitted preprocessor and decision_tree.pkl a fitted classifier")
        repair_pickle_compatibility(pre)
        if hasattr(pre, "feature_names_in_"):
            feature_cols = [str(c) for c in pre.feature_names_in_]       # the order the preprocessor was fitted with
        classes = [str(c) for c in tree.classes_]
        pipeline = Pipeline([("Preprocessing", pre), ("Model", tree)])   # same shape the rest of the app expects
        pipeline.predict_proba(build_input_frame(SMOKE_ROW, feature_cols))  # self-test at start-up
    except Exception as exc:
        try:
            import sklearn
            version = f" (running scikit-learn {sklearn.__version__}; the files were saved with 1.7.2)"
        except Exception:
            version = ""
        return None, feature_cols, classes, [f"The saved model could not run{version}: {exc}"]
    return pipeline, feature_cols, classes, []


def build_input_frame(values, cols):
    """One-row DataFrame in the exact column order the preprocessor was fitted with."""
    row = dict(values)
    if row.get("Education") == NOT_SPECIFIED:
        row["Education"] = np.nan          # the saved pipeline imputes the most frequent category
    if not str(row.get("City", "")).strip():
        row["City"] = np.nan               # blank city: imputed the same way
    df = pd.DataFrame([row])
    for c in CATEGORICAL_FEATURES:
        if c in df.columns:
            df[c] = df[c].astype(object)
    return df[list(cols)]


def fmt_value(col, v):
    if col in ("Income", "LoanAmount"):
        return f"${float(v):,.0f}"
    if col == "Age":
        return f"{int(round(float(v)))} years"
    if col == "CreditScore":
        return f"{int(round(float(v)))}"
    return str(v) if str(v).strip() else NOT_SPECIFIED


def explain_path(pipe, frame, values):
    """Walk the decision tree for this applicant and describe every rule that was applied."""
    pre, tree = pipe.named_steps["Preprocessing"], pipe.named_steps["Model"]
    names = [str(n) for n in pre.get_feature_names_out()]
    matrix = to_dense(pre.transform(frame))
    t = tree.tree_
    steps = []
    for node in tree.decision_path(matrix).indices:
        if t.children_left[node] == t.children_right[node]:
            continue                                   # leaf
        f = int(t.feature[node])
        thr, val = float(t.threshold[node]), float(matrix[0, f])
        raw = names[f].split("__", 1)[-1]
        cat = next((c for c in CATEGORICAL_FEATURES if raw.startswith(c + "_")), None)
        if cat:
            level = raw[len(cat) + 1:]
            is_level = val > thr
            title = f"{LABELS[cat]} is {level}" if is_level else f"{LABELS[cat]} is not {level}"
            detail = f"Applicant: {values.get(cat) or NOT_SPECIFIED}"
        else:
            bound = math.floor(thr)
            title = (f"{LABELS[raw]} is {fmt_value(raw, bound)} or below" if val <= thr
                     else f"{LABELS[raw]} is above {fmt_value(raw, bound)}")
            detail = f"Applicant: {fmt_value(raw, values[raw])}" if raw in values else ""
        steps.append({"title": title, "detail": detail})
    return steps


def predict_application(values):
    frame = build_input_frame(values, feature_cols)
    probs = pipeline.predict_proba(frame)[0]
    idx = int(np.argmax(probs))
    try:
        path = explain_path(pipeline, frame, values)
    except Exception:
        path = []
    return {"label": classes[idx], "index": idx, "confidence": float(probs[idx]),
            "probs": probs, "inputs": dict(values), "path": path}


@st.cache_data(show_spinner="Scoring the saved model on the held-out test split…")
def compute_evaluation(_pipe, clean, classes_t, feature_cols_t, model_stamp):
    """Recreate the notebook's 80/20 split (random_state=98) and score the saved pipeline.
    `model_stamp` only invalidates the cache when the pickle changes."""
    X, y = clean[list(feature_cols_t)], clean[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=TEST_SIZE, random_state=SPLIT_SEED)
    pred_test = _pipe.predict(X_test)
    proba = _pipe.predict_proba(X_test)
    pos = list(classes_t).index(POSITIVE)
    y_bin = (y_test == POSITIVE).astype(int).to_numpy()
    fpr, tpr, _ = roc_curve(y_bin, proba[:, pos])
    return {
        "train_accuracy": float((_pipe.predict(X_train) == y_train.to_numpy()).mean()),
        "test_accuracy": float((pred_test == y_test.to_numpy()).mean()),
        "y_true": y_test.to_numpy(), "y_pred": np.asarray(pred_test), "n_test": int(len(y_test)),
        "fpr": fpr, "tpr": tpr, "auc": float(roc_auc_score(y_bin, proba[:, pos])),
    }


def get_evaluation():
    if pipeline is None:
        return None
    try:
        return compute_evaluation(pipeline, clean, tuple(classes), tuple(feature_cols), PREPROCESSOR_PATH.stat().st_mtime + MODEL_PATH.stat().st_mtime)
    except Exception as exc:
        return {"error": str(exc)}


def feature_importance(pipe):
    """Decision-tree importances, with one-hot columns summed back to their original feature."""
    pre, tree = pipe.named_steps["Preprocessing"], pipe.named_steps["Model"]
    names = [str(n).split("__", 1)[-1] for n in pre.get_feature_names_out()]
    agg = {}
    for n, v in zip(names, tree.feature_importances_):
        base = next((c for c in CATEGORICAL_FEATURES if n.startswith(c + "_")), n)
        agg[base] = agg.get(base, 0.0) + float(v)
    return pd.Series(agg).sort_values()


# ============================================================
# UI HELPERS
# ============================================================
def _stretch(fn):
    """Streamlit renamed use_container_width -> width='stretch'; support both."""
    try:
        return {"width": "stretch"} if "width" in inspect.signature(fn).parameters else {"use_container_width": True}
    except (TypeError, ValueError):
        return {"use_container_width": True}


STRETCH_CHART = _stretch(st.plotly_chart)
STRETCH_BUTTON = _stretch(st.button)
PLOT_CONFIG = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}


def esc(value):
    return html.escape(str(value))


def hex_rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def status_color(label):
    return STATUS_COLORS.get(label, BRASS)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="card"><div class="m-label">{esc(label)}</div><div class="m-value">{esc(value)}</div>'
        f'<div class="m-note">{esc(note)}</div></div>', unsafe_allow_html=True)


def notice(text, kind="info"):
    """Themed message box (text may contain simple HTML; escape anything dynamic before passing it)."""
    st.markdown(f'<div class="notice {kind}">{text}</div>', unsafe_allow_html=True)


def page_header(title, caption=""):
    st.title(title)
    if caption:
        st.caption(caption)


def fmt_cell(v):
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return "—"
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if isinstance(v, (float, np.floating)):
        return f"{float(v):,.2f}".rstrip("0").rstrip(".")
    return str(v)


def render_table(df, index=False, index_label="", max_height=460):
    """Dark-themed HTML table (replaces the default Streamlit dataframe look)."""
    d = df.reset_index() if index else df
    if index and index_label:
        d = d.rename(columns={d.columns[0]: index_label})
    head = "".join(f"<th>{esc(c)}</th>" for c in d.columns)
    rows = []
    for row in d.itertuples(index=False, name=None):
        cells = []
        for v in row:
            is_num = isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))
            cells.append(f'<td class="{"num" if is_num else ""}">{esc(fmt_cell(v))}</td>')
        rows.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown(
        f'<div class="tbl-wrap" style="max-height:{max_height}px"><table class="tbl"><thead><tr>{head}</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>', unsafe_allow_html=True)


def render_report_table(report, labels):
    rows = []
    entries = [(c, report[c], False) for c in labels] + [
        ("Macro average", report["macro avg"], True), ("Weighted average", report["weighted avg"], True)]
    for name, r, is_avg in entries:
        dot = "" if is_avg else f'<span style="display:inline-block;width:9px;height:9px;border-radius:50%;background:{status_color(name)};margin-right:8px"></span>'
        rows.append(
            f'<tr class="{"avg" if is_avg else ""}"><td>{dot}{esc(name)}</td>'
            f'<td class="metric">{r["precision"]:.3f}</td><td class="metric">{r["recall"]:.3f}</td>'
            f'<td class="metric">{r["f1-score"]:.3f}</td><td class="num">{int(r["support"]):,}</td></tr>')
    st.markdown(
        '<div class="tbl-wrap"><table class="tbl report-table"><thead><tr><th>Loan status</th><th>Precision</th><th>Recall</th>'
        '<th>F1-score</th><th class="r">Support</th></tr></thead><tbody>' + "".join(rows) + '</tbody></table></div>',
        unsafe_allow_html=True)


def input_chips_html(values):
    order = ["Income", "LoanAmount", "CreditScore", "Age", "Gender", "Education", "City", "EmploymentType"]
    chips = [f'<div class="in-chip"><div class="k">{esc(LABELS[c])}</div><div class="v">{esc(fmt_value(c, values[c]))}</div></div>'
             for c in order if c in values]
    return '<div class="in-grid">' + "".join(chips) + "</div>"


def ring_gauge(pct, color, gid):
    """Animated SVG ring that draws itself to `pct` (0 to 1)."""
    r = 82
    c = 2 * math.pi * r
    off = c * (1 - pct)
    return (
        f'<svg class="ring" viewBox="0 0 200 200" role="img" aria-label="Confidence {pct:.0%}">'
        f'<defs><linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{color}"/>'
        f'<stop offset="1" stop-color="#F3EFE4"/></linearGradient></defs>'
        f'<circle cx="100" cy="100" r="{r}" fill="none" stroke="rgba(176,214,196,.12)" stroke-width="12"/>'
        f'<circle class="ring-arc" cx="100" cy="100" r="{r}" fill="none" stroke="url(#{gid})" stroke-width="12" '
        f'stroke-linecap="round" stroke-dasharray="{c:.2f}" stroke-dashoffset="{off:.2f}" style="--c:{c:.2f}" '
        f'transform="rotate(-90 100 100)"/>'
        f'<text x="100" y="106" text-anchor="middle" class="ring-num">{pct:.1%}</text>'
        f'<text x="100" y="128" text-anchor="middle" class="ring-sub">confidence</text></svg>')


EMBLEM_SVG = (
    '<svg class="emblem" viewBox="0 0 200 200" aria-hidden="true">'
    '<defs><linearGradient id="emb-g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#F3DFA8"/>'
    '<stop offset="1" stop-color="#B98E43"/></linearGradient></defs>'
    '<circle cx="100" cy="100" r="88" fill="none" stroke="rgba(216,181,109,.20)" stroke-width="1"/>'
    '<circle cx="100" cy="100" r="62" fill="none" stroke="rgba(176,214,196,.14)" stroke-width="1"/>'
    '<circle class="orbit" cx="100" cy="100" r="88" fill="none" stroke="url(#emb-g)" stroke-width="3" stroke-linecap="round" stroke-dasharray="150 410"/>'
    '<circle class="orbit o2" cx="100" cy="100" r="62" fill="none" stroke="#4FD1A1" stroke-width="3" stroke-linecap="round" stroke-dasharray="80 310"/>'
    '<path class="tick" d="M72 102 L92 122 L132 78" fill="none" stroke="url(#emb-g)" stroke-width="9" stroke-linecap="round" stroke-linejoin="round"/>'
    '</svg>')


def render_footer():
    st.markdown(
        '<hr><div class="foot"><b>Loan Approval Prediction</b><br>'
        'Machine learning project built on a Decision Tree classifier<br>'
        f'Author: {esc(AUTHOR)}</div>', unsafe_allow_html=True)


# ============================================================
# CHART DESIGN SYSTEM (every Plotly figure goes through style_fig)
# ============================================================
def style_fig(fig, height=380, title=None, legend=True):
    fig.update_layout(
        height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_BODY, color=MUTED, size=12),
        margin=dict(l=24, r=24, t=56 if title else 24, b=24),
        title=dict(text=title or "", font=dict(family=FONT_BODY, size=16, color=IVORY), x=0.01, xanchor="left"),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="top", y=-0.16, xanchor="center", x=0.5,
                    bgcolor="rgba(0,0,0,0)", font=dict(color=IVORY, size=12), title_text=""),
        hoverlabel=dict(bgcolor=PANEL, bordercolor=BRASS, font=dict(family=FONT_BODY, color=IVORY, size=12)),
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED),
                title_font=dict(color=IVORY, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    return fig


def show_chart(fig):
    st.plotly_chart(fig, config=PLOT_CONFIG, **STRETCH_CHART)


# ============================================================
# LOAD RESOURCES
# ============================================================
data = load_dataset()
pipeline, feature_cols, classes, artifact_problems = load_model_artifacts()
model_ok = pipeline is not None
clean = clean_dataset(data) if data is not None else None

# ============================================================
# HEADER + NAVIGATION
# ============================================================
pill = ('<div class="live-pill"><span class="live-dot"></span>Decision model online</div>' if model_ok else
        '<div class="live-pill off"><span class="live-dot"></span>Decision model unavailable</div>')
st.markdown(
    '<div class="hero"><div class="hero-copy">' + pill +
    '<h1>Loan Approval Intelligence</h1>'
    '<p>A transparent decision-tree model scores each applicant '
    'and shows the exact rules behind every outcome.</p></div>' + EMBLEM_SVG + '</div>',
    unsafe_allow_html=True)

PAGES = ["Overview", "Loan Decision", "Model Insights", "Loan Analytics", "Data Explorer", "About"]
page = st.radio("Main navigation", PAGES, horizontal=True, label_visibility="collapsed", key="nav")
st.markdown("---")

if data is None:
    notice(f"<b>Dataset not found.</b> Place <code>{esc(DATA_PATH.name)}</code> in the same folder as this script: {esc(BASE_DIR)}", "error")
    render_footer()
    st.stop()


# ============================================================
# PAGE: OVERVIEW
# ============================================================
def approval_rate(frame):
    return float((frame[TARGET] == POSITIVE).mean() * 100) if len(frame) else float("nan")


def render_overview():
    page_header("Project overview")
    n, removed = len(clean), len(data) - len(clean)
    approved = int((clean[TARGET] == POSITIVE).sum())
    a, b, c, d = st.columns(4)
    with a: metric_card("Applications analysed", f"{n:,}", f"{removed} invalid rows removed from {len(data):,}")
    with b: metric_card("Approval rate", f"{approved / n:.1%}", f"{approved:,} approved, {n - approved:,} rejected")
    with c: metric_card("Average credit score", f"{clean['CreditScore'].mean():.0f}", f"Median income ${clean['Income'].median():,.0f}")
    with d: metric_card("Model test accuracy", f"{NOTEBOOK_DT['test_accuracy']:.2%}", f"Decision tree, {NOTEBOOK_DT['test_samples']} held-out applicants")
    st.write("")

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        counts = clean[TARGET].value_counts()
        fig = px.pie(counts.rename_axis("Status").reset_index(name="Applications"), names="Status", values="Applications",
                     hole=.64, color="Status", color_discrete_map=STATUS_COLORS)
        fig.update_traces(textposition="outside", textinfo="label+percent", textfont=dict(color=IVORY),
                          marker=dict(line=dict(color=BG, width=2)),
                          hovertemplate="%{label}<br>%{value:,} applications (%{percent})<extra></extra>")
        fig.add_annotation(text=f"{n:,}<br>applications", x=.5, y=.5, showarrow=False, font=dict(size=15, color=IVORY, family=FONT_BODY))
        show_chart(style_fig(fig, 380, title="Loan status distribution", legend=False))
    with right:
        st.markdown("### What the data shows")
        by_emp = clean.groupby("EmploymentType")[TARGET].apply(lambda s: (s == POSITIVE).mean() * 100)
        low, high = clean[clean["CreditScore"] <= 600], clean[clean["CreditScore"] > 600]
        inc_low, inc_high = clean[clean["Income"] < 30000], clean[clean["Income"] > 70000]
        insights = [
            (f"{approval_rate(low):.0f}%", f"of applicants with a credit score of 600 or below are approved, against {approval_rate(high):.0f}% above 600."),
            (f"{by_emp.max():.0f}%", f"approval for {by_emp.idxmax().lower()} applicants, against {by_emp.min():.0f}% for {by_emp.idxmin().lower()} applicants."),
            (f"{approval_rate(inc_low):.0f}%", f"approval when income is under $30,000, against {approval_rate(inc_high):.0f}% when income is over $70,000."),
        ]
        for big, text in insights:
            st.markdown(f'<div class="insight"><div class="big">{big}</div><div class="txt">{esc(text)}</div></div>', unsafe_allow_html=True)
        notice("<b>Read this before trusting a result.</b> The model learns whatever the dataset contains. Here, lower credit scores, "
               "lower incomes and unemployment are linked with approval, which is the opposite of conventional lending practice. "
               "Treat outcomes as a demonstration of the pipeline, not as lending advice.", "warn")

    st.markdown("### How a decision is made")
    steps = [("1", "Collect", "Eight applicant details are entered or selected."),
             ("2", "Prepare", "Missing values are filled and categories are one-hot encoded."),
             ("3", "Classify", "A depth-5 decision tree follows yes/no rules to a verdict."),
             ("4", "Explain", "The verdict, confidence and the rules applied are shown.")]
    for col, (num, title, desc) in zip(st.columns(4), steps):
        with col:
            st.markdown(f'<div class="card"><div class="step" style="border:0;background:none;padding:0"><div class="n">{num}</div>'
                        f'<div><b>{title}</b><span>{desc}</span></div></div></div>', unsafe_allow_html=True)
    if not model_ok:
        notice("Predictions and live model evaluation are unavailable because the model files are missing or could not be loaded. "
               "Open <b>Loan Decision</b> for details.", "warn")


# ============================================================
# PAGE: LOAN DECISION
# ============================================================
def make_slider(col, domain):
    meta = SLIDERS[col]
    lo, hi, default = domain[col]
    return st.slider(meta["label"], min_value=lo, max_value=hi, value=default, step=meta["step"],
                     format=meta["fmt"], help=meta["help"], key=f"in_{col}")


def show_decision(pred, current_values):
    label, conf, probs = pred["label"], pred["confidence"], pred["probs"]
    color = status_color(label)
    st.markdown("---")
    st.markdown("### Decision")
    if pred["inputs"] != current_values:
        notice("The inputs have changed since this evaluation. Select <b>Evaluate application</b> again to refresh the result.", "warn")

    left, right = st.columns([.85, 1.15], gap="large")
    with left:
        sentence = "The model expects this application to be approved." if label == POSITIVE else "The model expects this application to be rejected."
        st.markdown(
            f'<div class="result" style="--vc:{color};--vg:{hex_rgba(color, .30)}">'
            f'{ring_gauge(conf, color, "ring-grad")}'
            f'<div class="verdict-word" style="color:{color}">{esc(label)}</div>'
            f'<div class="muted">{esc(sentence)}</div></div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="sec-title">Rules applied to this applicant</div>', unsafe_allow_html=True)
        if pred["path"]:
            items = "".join(f'<div class="step"><div class="n">{i}</div><div><b>{esc(s["title"])}</b><span>{esc(s["detail"])}</span></div></div>'
                            for i, s in enumerate(pred["path"], 1))
            st.markdown(f'<div class="pipe">{items}</div>', unsafe_allow_html=True)
        else:
            notice("The rule path is not available for this model version.")
    if conf < 0.75:
        notice("Confidence is below 75%, so this applicant sits close to a decision boundary. Try nearby values to see how the outcome changes.", "warn")

    order = np.argsort(probs)
    names = [classes[i] for i in order]
    top = pred["index"]
    fig = go.Figure(go.Bar(
        x=[float(probs[i]) for i in order], y=names, orientation="h",
        marker=dict(color=[status_color(n) for n in names], opacity=[1.0 if i == top else 0.45 for i in order],
                    line=dict(color=[IVORY if i == top else "rgba(0,0,0,0)" for i in order], width=[2 if i == top else 0 for i in order])),
        text=[f"{probs[i]:.1%}" for i in order], textposition="outside", cliponaxis=False,
        textfont=dict(color=IVORY), hovertemplate="%{y}: %{x:.2%}<extra></extra>"))
    fig.update_xaxes(range=[0, 1.14], tickformat=".0%", title="Model probability")
    show_chart(style_fig(fig, 280, title="Probability by outcome", legend=False))


def render_predict():
    page_header("Evaluate an application", "Enter the eight details the model uses, then run the evaluation.")
    if not model_ok:
        notice("<b>The trained model is not available.</b>", "error")
        for path, label in REQUIRED_FILES[1:]:
            st.write(f"{'✅' if path.exists() else '❌'} `{path.name}`: {label}")
        for problem in artifact_problems:
            notice(esc(problem), "error")
        notice(f"Place all of the files above in: {esc(BASE_DIR)}")
        return

    domain = get_input_domain(clean)
    values = {}
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="sec-title">Financial profile</div>', unsafe_allow_html=True)
        for col in ["Income", "LoanAmount", "CreditScore", "Age"]:
            values[col] = make_slider(col, domain)
    with right:
        st.markdown('<div class="sec-title">Personal and employment details</div>', unsafe_allow_html=True)
        genders = sorted(clean["Gender"].dropna().unique().tolist())
        values["Gender"] = st.selectbox("Gender", genders, key="in_Gender", help="Applicant's gender as recorded in the dataset.")
        found = clean["Education"].dropna().unique().tolist()
        edu_opts = [e for e in EDUCATION_ORDER if e in found] + sorted(e for e in found if e not in EDUCATION_ORDER) + [NOT_SPECIFIED]
        values["Education"] = st.selectbox("Education", edu_opts, key="in_Education",
                                           index=edu_opts.index("Bachelors") if "Bachelors" in edu_opts else 0,
                                           help="Highest education level. Choose 'Not specified' to leave it blank; the model fills in the most common value.")
        known_cities = sorted(clean["City"].dropna().unique().tolist())
        city_text = st.text_input("City", value="Chicago" if "Chicago" in known_cities else known_cities[0], max_chars=60,
                                  key="in_City", placeholder="Type any city name",
                                  help="Type any city. Cities the model was not trained on are treated as unknown.").strip()
        match = next((c for c in known_cities if c.lower() == city_text.lower()), None)
        values["City"] = match or city_text
        if not city_text:
            st.caption("Left blank: the model fills in the most common city.")
        elif not match:
            st.caption(f"“{city_text}” is not in the training data ({', '.join(known_cities)}), so the model treats it as an unknown city.")
        jobs = sorted(clean["EmploymentType"].dropna().unique().tolist())
        values["EmploymentType"] = st.selectbox("Employment type", jobs, key="in_Employment",
                                                index=jobs.index("Salaried") if "Salaried" in jobs else 0,
                                                help="Applicant's employment status.")

    st.markdown('<div class="sec-title" style="margin-top:.6rem">Current input</div>', unsafe_allow_html=True)
    st.markdown(input_chips_html(values), unsafe_allow_html=True)
    # if values["Income"] > 0:
        # st.caption(f"The requested loan is {values['LoanAmount'] / values['Income']:.0%} of annual income. "
        #            "This ratio is shown for context only; the model does not use it.")

    if st.button("Evaluate application", type="primary", key="evaluate", **STRETCH_BUTTON):
        try:
            st.session_state["prediction"] = predict_application(values)
        except Exception as exc:
            st.session_state.pop("prediction", None)
            notice(f"<b>Evaluation failed:</b> {esc(exc)}", "error")
            try:
                import sklearn
                notice(f"The pickle files were saved with scikit-learn 1.7.2. You are running {esc(sklearn.__version__)}. "
                       "If the versions differ, run <code>pip install scikit-learn==1.7.2</code>.")
            except Exception:
                pass
    if "prediction" in st.session_state:
        show_decision(st.session_state["prediction"], values)


# ============================================================
# PAGE: MODEL INSIGHTS
# ============================================================
def render_comparison():
    st.markdown("### Model comparison")
    st.markdown('<div class="panel">Five algorithms were trained on the same data and scored on one shared held-out test set '
                f'of {NOTEBOOK_DT["test_samples"]} applicants.</div>', unsafe_allow_html=True)
    st.write("")
    ranked = sorted(NOTEBOOK_COMPARISON.items(), key=lambda kv: kv[1])
    fig = go.Figure()
    for family, color, picked in [("Selected model", BRASS, True), ("Other candidates", SLATE, False)]:
        items = [(n, v) for n, v in ranked if (n == SELECTED_MODEL) == picked]
        fig.add_trace(go.Bar(
            x=[v * 100 for _, v in items], y=[n for n, _ in items], orientation="h", name=family, marker=dict(color=color),
            text=[f"{v * 100:.2f}%" for _, v in items], textposition="outside", cliponaxis=False, textfont=dict(color=IVORY),
            hovertemplate="%{y}<br>Test accuracy: %{x:.2f}%<extra>" + family + "</extra>"))
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(categoryorder="array", categoryarray=[n for n, _ in ranked])
    fig.update_xaxes(range=[80, 100], title="Test accuracy (%), axis starts at 80%")
    show_chart(style_fig(fig, 400, title="Test accuracy by algorithm"))
    st.caption("The Decision Tree and Random Forest tie at 97.49% on this split. The Decision Tree was chosen because every one of its "
               "decisions can be traced to a short list of readable rules.")

    st.markdown("### Why a Decision Tree")
    st.markdown(
        '<div class="reason-grid">'
        '<div class="card"><h4>Every decision is explainable</h4><p>A prediction is a path of yes/no rules. The Loan Decision page lists the exact rules applied to each applicant.</p></div>'
        f'<div class="card"><h4>Top-tier accuracy</h4><p>{NOTEBOOK_DT["test_accuracy"]:.2%} on unseen applicants, matching the best of the five candidates.</p></div>'
        f'<div class="card"><h4>Stable on new data</h4><p>Train {NOTEBOOK_DT["train_accuracy"]:.2%}, test {NOTEBOOK_DT["test_accuracy"]:.2%} and a 5-fold cross-validation mean of {NOTEBOOK_DT["cv_mean"]:.2%}. '
        f'Depth is capped at {NOTEBOOK_DT["max_depth"]} so the tree cannot simply memorise the data.</p></div>'
        '<div class="card"><h4>Fast and lightweight</h4><p>Predictions take milliseconds and need no feature scaling, because trees split on raw values.</p></div>'
        '</div>', unsafe_allow_html=True)


def render_validation(ev):
    st.markdown("### Cross-validation")
    scores = [s * 100 for s in NOTEBOOK_DT["cv_scores"]]
    fig = go.Figure(go.Bar(x=[f"Fold {i}" for i in range(1, len(scores) + 1)], y=scores, marker=dict(color=SLATE),
                           text=[f"{s:.2f}%" for s in scores], textposition="outside", cliponaxis=False, textfont=dict(color=IVORY),
                           hovertemplate="%{x}: %{y:.2f}%<extra></extra>"))
    fig.add_hline(y=NOTEBOOK_DT["cv_mean"] * 100, line_dash="dot", line_color=BRASS,
                  annotation_text=f"Mean {NOTEBOOK_DT['cv_mean']:.2%}", annotation_font_color=BRASS)
    fig.update_yaxes(range=[94, 98.2], title="Accuracy (%), axis starts at 94%")
    show_chart(style_fig(fig, 340, title="Accuracy across the five training folds", legend=False))


def render_evaluation(ev):
    st.markdown("### Performance evaluation")
    if ev is None:
        notice("Live evaluation needs the model files. See the Loan Decision page for details.", "warn")
        return
    if "error" in ev:
        notice(f"<b>Could not reproduce the evaluation:</b> {esc(ev['error'])}", "error")
        notice("Check that pipeline.pkl and decision_tree.pkl were saved from the same notebook run and that scikit-learn is version 1.7.2.")
        return
    y_true, y_pred = ev["y_true"], ev["y_pred"]
    a, b, c, d = st.columns(4)
    with a: metric_card("Training accuracy", f"{ev['train_accuracy']:.2%}", "80% training split")
    with b: metric_card("Test accuracy", f"{ev['test_accuracy']:.2%}", f"{ev['n_test']:,} unseen applicants")
    with c: metric_card("Cross-validation mean", f"{NOTEBOOK_DT['cv_mean']:.2%}", "5 folds of the training set")
    with d: metric_card("ROC AUC", f"{ev['auc']:.3f}", "Approved vs rejected")
    st.write("")

    left, right = st.columns([1, 1.1], gap="large")
    with left:
        cm = confusion_matrix(y_true, y_pred, labels=classes)
        fig = px.imshow(cm, x=classes, y=classes, text_auto=True, aspect="auto",
                        color_continuous_scale=["#11201B", "#2B6F58", "#4FD1A1"],
                        labels=dict(x="Predicted", y="Actual", color="Applicants"))
        fig.update_traces(textfont=dict(color=IVORY, size=16), hovertemplate="Actual %{y}<br>Predicted %{x}<br>%{z} applicants<extra></extra>")
        fig.update_xaxes(side="bottom", showgrid=False)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        fig.update_coloraxes(showscale=False)
        show_chart(style_fig(fig, 400, title="Confusion matrix", legend=False))
    with right:
        st.markdown('<div class="sec-title">Classification report</div>', unsafe_allow_html=True)
        report = classification_report(y_true, y_pred, labels=classes, output_dict=True, zero_division=0)
        render_report_table(report, classes)

    left, right = st.columns(2, gap="medium")
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ev["fpr"], y=ev["tpr"], mode="lines", name="Decision tree", fill="tozeroy",
                                 line=dict(color=BRASS, width=3), fillcolor="rgba(216,181,109,.14)",
                                 hovertemplate="False positive rate %{x:.2f}<br>True positive rate %{y:.2f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess", line=dict(color=MUTED, width=1.5, dash="dot")))
        fig.update_xaxes(title="False positive rate")
        fig.update_yaxes(title="True positive rate")
        show_chart(style_fig(fig, 380, title=f"ROC curve (AUC {ev['auc']:.3f})"))
    with right:
        imp = feature_importance(pipeline)
        fig = go.Figure(go.Bar(
            x=[v * 100 for v in imp.values], y=[LABELS.get(n, n) for n in imp.index], orientation="h", marker=dict(color=OK),
            text=[f"{v * 100:.1f}%" for v in imp.values], textposition="outside", cliponaxis=False, textfont=dict(color=IVORY),
            hovertemplate="%{y}: %{x:.1f}% of the tree's decisions<extra></extra>"))
        fig.update_xaxes(range=[0, max(imp.values) * 100 * 1.2], title="Importance (%)")
        show_chart(style_fig(fig, 380, title="What drives the decisions", legend=False))


def render_model():
    page_header("Model insights")
    render_comparison()
    render_validation(None)
    if not model_ok:
        for problem in artifact_problems:
            notice(esc(problem), "error")
    render_evaluation(get_evaluation())


# ============================================================
# PAGE: LOAN ANALYTICS
# ============================================================
def approval_by(view, col, title, height=340):
    tmp = view.assign(**{col: view[col].fillna(NOT_SPECIFIED)})
    g = (tmp.groupby(col).agg(Rate=(TARGET, lambda s: (s == POSITIVE).mean() * 100), Records=(TARGET, "size"))
         .reset_index().sort_values("Rate", ascending=False))
    fig = go.Figure(go.Bar(
        x=g[col], y=g["Rate"], marker=dict(color=BRASS), customdata=g["Records"],
        text=[f"{r:.0f}%" for r in g["Rate"]], textposition="outside", cliponaxis=False, textfont=dict(color=IVORY),
        hovertemplate="%{x}<br>Approval rate: %{y:.1f}%<br>%{customdata:,} applications<extra></extra>"))
    fig.update_yaxes(range=[0, 112], title="Approval rate (%)")
    fig.update_xaxes(title="")
    return style_fig(fig, height, title=title, legend=False)


def outcome_scatter(sample, x, y, title, x_title, y_title, height=380):
    """Scatter of two numeric features, coloured by loan outcome."""
    fig = px.scatter(sample, x=x, y=y, color=TARGET, color_discrete_map=STATUS_COLORS, opacity=.6,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
    fig.update_traces(marker=dict(size=6))
    fig.update_xaxes(title=x_title)
    fig.update_yaxes(title=y_title)
    return style_fig(fig, height, title=title)


def render_analytics():
    page_header("Loan analytics")
    status_opts = sorted(clean[TARGET].unique().tolist())
    emp_opts = sorted(clean["EmploymentType"].dropna().unique().tolist())
    f1, f2 = st.columns(2)
    with f1: sel_status = st.multiselect("Loan status", status_opts, default=status_opts)
    with f2: sel_emp = st.multiselect("Employment type", emp_opts, default=emp_opts)
    view = clean[clean[TARGET].isin(sel_status) & clean["EmploymentType"].isin(sel_emp)]
    if view.empty:
        notice("No applications match the current filters. Select at least one option in each filter to see the charts.", "warn")
        return

    a, b, c, d = st.columns(4)
    with a: metric_card("Applications", f"{len(view):,}", "In the current selection")
    with b: metric_card("Approval rate", f"{approval_rate(view):.1f}%", "Share marked Approved")
    with c: metric_card("Average income", f"${view['Income'].mean():,.0f}", "Missing incomes ignored")
    with d: metric_card("Average credit score", f"{view['CreditScore'].mean():.0f}", "Missing scores ignored")
    st.write("")

    sample = view.sample(min(len(view), 1500), random_state=7)     # shared by all scatter plots (speed)
    left, right = st.columns(2, gap="medium")
    with left:
        edges, names = [299, 399, 499, 599, 699, 799, 899], ["300-399", "400-499", "500-599", "600-699", "700-799", "800-849"]
        bands = pd.cut(view["CreditScore"], bins=edges, labels=names)
        g = (view.assign(Band=bands).groupby("Band", observed=True)
             .agg(Rate=(TARGET, lambda s: (s == POSITIVE).mean() * 100), Records=(TARGET, "size")).reset_index())
        fig = go.Figure(go.Bar(
            x=g["Band"].astype(str), y=g["Rate"], marker=dict(color=BRASS), customdata=g["Records"],
            text=[f"{r:.0f}%" for r in g["Rate"]], textposition="outside", cliponaxis=False, textfont=dict(color=IVORY),
            hovertemplate="Credit score %{x}<br>Approval rate: %{y:.1f}%<br>%{customdata:,} applications<extra></extra>"))
        fig.update_yaxes(range=[0, 112], title="Approval rate (%)")
        fig.update_xaxes(title="Credit score band")
        show_chart(style_fig(fig, 400, title="Approval rate by credit score", legend=False))
        st.caption("Approval drops sharply once the credit score passes 600. This is the first rule the decision tree learned.")
    with right:
        show_chart(outcome_scatter(sample, "CreditScore", "Income", "Income vs credit score by outcome",
                                   "Credit score", "Annual income ($)", 400))

    left, right = st.columns(2, gap="medium")
    with left:
        show_chart(outcome_scatter(sample, "CreditScore", "LoanAmount", "Loan amount vs credit score by outcome",
                                   "Credit score", "Loan amount ($)"))
    with right:
        show_chart(outcome_scatter(sample, "LoanAmount", "Income", "Income vs loan amount by outcome",
                                   "Loan amount ($)", "Annual income ($)"))

    left, right = st.columns(2, gap="medium")
    with left:
        fig = px.histogram(view, x="Income", color=TARGET, nbins=40, barmode="overlay", opacity=.7,
                           color_discrete_map=STATUS_COLORS, category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_xaxes(title="Annual income ($)")
        fig.update_yaxes(title="Applications")
        show_chart(style_fig(fig, 360, title="Income distribution"))
    with right:
        fig = px.histogram(view, x="CreditScore", color=TARGET, nbins=40, barmode="overlay", opacity=.7,
                           color_discrete_map=STATUS_COLORS, category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_xaxes(title="Credit score")
        fig.update_yaxes(title="Applications")
        show_chart(style_fig(fig, 360, title="Credit score distribution"))

    left, right = st.columns(2, gap="medium")
    with left:
        fig = px.box(view, x=TARGET, y="LoanAmount", color=TARGET, color_discrete_map=STATUS_COLORS, points=False,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_xaxes(title="")
        fig.update_yaxes(title="Loan amount ($)")
        show_chart(style_fig(fig, 360, title="Loan amount by outcome", legend=False))
    with right:
        fig = px.box(view, x=TARGET, y="Age", color=TARGET, color_discrete_map=STATUS_COLORS, points=False,
                     category_orders={TARGET: [POSITIVE, NEGATIVE]})
        fig.update_xaxes(title="")
        fig.update_yaxes(title="Age (years)")
        show_chart(style_fig(fig, 360, title="Age by outcome", legend=False))

    st.markdown("### Approval rate by applicant group")
    left, right = st.columns(2, gap="medium")
    with left: show_chart(approval_by(view, "EmploymentType", "Employment type"))
    with right: show_chart(approval_by(view, "Education", "Education"))
    left, right = st.columns(2, gap="medium")
    with left: show_chart(approval_by(view, "City", "City"))
    with right: show_chart(approval_by(view, "Gender", "Gender"))

    left, right = st.columns(2, gap="medium")
    with left:
        corr = view[NUMERIC_FEATURES].corr()
        fig = px.imshow(corr, x=[LABELS[c] for c in corr.columns], y=[LABELS[c] for c in corr.index], text_auto=".2f",
                        zmin=-1, zmax=1, aspect="auto", color_continuous_scale=["#9A4A44", "#11201B", "#2F9A78"])
        fig.update_traces(textfont=dict(color=IVORY, size=12), hovertemplate="%{y} vs %{x}<br>r = %{z:.2f}<extra></extra>")
        fig.update_xaxes(showgrid=False)
        fig.update_yaxes(showgrid=False, autorange="reversed")
        fig.update_coloraxes(showscale=False)
        show_chart(style_fig(fig, 380, title="Correlation between numeric features", legend=False))
        st.caption("The numeric inputs are almost uncorrelated with each other, so each carries separate information.")
    with right:
        st.markdown('<div class="sec-title">Selection summary by loan status</div>', unsafe_allow_html=True)
        summary = view.groupby(TARGET).agg(
            Applications=("Age", "size"), **{"Avg age": ("Age", "mean"), "Avg income ($)": ("Income", "mean"),
                                             "Avg loan ($)": ("LoanAmount", "mean"), "Avg credit score": ("CreditScore", "mean")}).round(0)
        render_table(summary, index=True, index_label="Loan status", max_height=330)
        st.caption("Quick numeric summary for the applications currently selected.")


# ============================================================
# PAGE: DATA EXPLORER
# ============================================================
def render_explorer():
    page_header("Data explorer")
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Rows", f"{len(data):,}", "Original records")
    with c2: metric_card("Columns", f"{data.shape[1]}", "Including the target")
    with c3: metric_card("Missing values", f"{int(data.isna().sum().sum())}", "Across all columns")
    with c4: metric_card("Duplicate rows", f"{int(data.duplicated().sum())}", "Exact duplicates")

    st.markdown("### Cleaning applied before training")
    miss = data.isna().sum()
    miss_text = ", ".join(f"{k} ({int(v)})" for k, v in miss.items() if v > 0) or "none"
    st.markdown(
        '<div class="panel"><div class="kv">'
        f'<div class="k">Invalid loans</div><div class="v">{len(data) - len(clean)} rows with a loan amount of zero or less were removed ({len(clean):,} remain).</div>'
        f'<div class="k">Dropped column</div><div class="v">YearsExperience was excluded from the model inputs.</div>'
        f'<div class="k">Missing values</div><div class="v">{esc(miss_text)}. The pipeline fills numbers with the median and categories with the most common value.</div>'
        '</div></div>', unsafe_allow_html=True)

    st.markdown("### Preview records")
    chosen = st.multiselect("Choose columns", data.columns.tolist(), default=data.columns.tolist())
    if chosen:
        render_table(data[chosen].head(100), max_height=420)
        st.caption("Showing the first 100 records.")
    else:
        notice("Choose at least one column to preview.", "warn")
    st.markdown("### Descriptive statistics")
    render_table(data.describe(include="all").T, index=True, index_label="Column", max_height=420)
    st.markdown("### Data quality")
    quality = pd.DataFrame({"Data type": data.dtypes.astype(str), "Missing values": data.isna().sum(), "Unique values": data.nunique()})
    render_table(quality, index=True, index_label="Column", max_height=420)


# ============================================================
# PAGE: ABOUT
# ============================================================
def render_about():
    page_header("About this project")
    try:
        n_encoded = len(pipeline.named_steps["Preprocessing"].get_feature_names_out())
    except Exception:
        n_encoded = 17
    left, right = st.columns([1.05, 1], gap="large")
    with left:
        badges = "".join(f'<span class="badge" style="color:{c};border-color:{hex_rgba(c, .4)};background:{hex_rgba(c, .10)}">{n}</span>'
                         for n, c in STATUS_COLORS.items())
        st.markdown(
            '<div class="panel"><h3>About the project</h3>'
            '<p>Loan screening decides whether an application should be approved or rejected from the applicant\'s profile. '
            'This project does that with a Decision Tree classifier trained on a labelled loan dataset.</p>'
            '<p>The model reads eight inputs: age, income, loan amount, credit score, gender, education, city and employment type. '
            'It returns a probability for each of the two outcomes and reports the more likely one, together with the rules it followed.</p>'
            f'<div style="margin-top:12px">{badges}</div></div>', unsafe_allow_html=True)
        st.write("")
        rows = [("Task", "Loan approval classification"), ("Framework", "scikit-learn"), ("Model", f"Decision Tree (max depth {NOTEBOOK_DT['max_depth']}, Gini)"),
                ("Preprocessing", "Median / most-frequent imputation + OneHotEncoder"), ("Input features", "8"),
                ("Encoded features", str(n_encoded)), ("Output classes", "2")]
        kv = "".join(f'<div class="k">{esc(k)}</div><div class="v">{esc(v)}</div>' for k, v in rows)
        st.markdown(f'<div class="panel"><h3>Technical summary</h3><div class="kv">{kv}</div></div>', unsafe_allow_html=True)
    with right:
        steps = [("Enter details", "You choose the applicant's financial and personal details."),
                 ("Validate input", "Sliders keep each number inside sensible limits, and the city can be typed freely."),
                 ("Fill and encode", "Blank values are imputed and categories are one-hot encoded by the saved pipeline."),
                 ("Run the decision tree", f"The tree follows up to {NOTEBOOK_DT['max_depth']} yes/no rules on the {n_encoded} encoded features."),
                 ("Show the result", "The verdict, confidence, probabilities and the rules applied are displayed.")]
        items = "".join(f'<div class="step"><div class="n">{i}</div><div><b>{t}</b><span>{d}</span></div></div>' for i, (t, d) in enumerate(steps, 1))
        st.markdown(f'<div class="sec-title">Prediction pipeline</div><div class="pipe">{items}</div>', unsafe_allow_html=True)

    st.markdown("### Input features")
    info = pd.DataFrame({
        "Feature": [LABELS[c] for c in FEATURES],
        "Type": ["Number"] * 4 + ["Category", "Category", "Text", "Category"],
        "Description": ["Applicant's age in years", "Yearly income in US dollars", "Amount requested", "Credit score (100 to 1000)",
                        "Male or Female", "High School, Bachelors, Masters or PhD (may be left blank)", "Any city name (trained on Chicago, Houston, New York and San Francisco)",
                        "Salaried, Self-Employed or Unemployed"]})
    render_table(info, max_height=420)

    st.markdown("### Important notes")
    notice("This prediction comes from a machine learning model and may be wrong. The confidence score is the share of similar training "
           "applicants that received the same outcome. It does not guarantee the prediction is correct."," warn")
    notice("This project is built for education and demonstration. It is not a real time Loan Approval system and must not be used for real lending."," warn")


# ============================================================
# ROUTER
# ============================================================
{
    "Overview": render_overview,
    "Loan Decision": render_predict,
    "Model Insights": render_model,
    "Loan Analytics": render_analytics,
    "Data Explorer": render_explorer,
    "About": render_about,
}[page]()
render_footer()
