from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd
import requests
import streamlit as st


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "github_abandonment_model.pkl"
DATA_CANDIDATES = [
    BASE_DIR / "Dataset" / "github_processed.csv",
    BASE_DIR / "github_processed.csv",
]
FEATURES = [
    "stars",
    "forks",
    "days_since_last_push",
    "repo_age_days",
    "open_issues",
]
GITHUB_API = "https://api.github.com"

st.set_page_config(
    page_title="RepoPulse · GitHub Health Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Instrument+Serif:ital@0;1&family=JetBrains+Mono:wght@400;500&display=swap');

:root{
  --ink:#090D15;
  --panel:rgba(255,255,255,.028);
  --panel-2:rgba(255,255,255,.05);
  --line:rgba(255,255,255,.075);
  --line-strong:rgba(255,255,255,.15);
  --text:#E9EEF7;
  --muted:#8995AA;
  --mint:#6FE3C4;
  --violet:#A78BFA;
  --rose:#F08A8A;
}

html, body, [class*="css"], .stApp, .stMarkdown, p, label, span, div{
  font-family:'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp{
  background:
    radial-gradient(900px 520px at 88% -10%, rgba(167,139,250,.14), transparent 62%),
    radial-gradient(820px 500px at -5% 8%, rgba(111,227,196,.10), transparent 58%),
    linear-gradient(180deg,#090D15 0%,#0A0F19 55%,#080C13 100%);
  color:var(--text);
}

[data-testid="stHeader"]{ background:transparent; }
[data-testid="stToolbar"]{ right:1rem; }

.block-container{
  max-width:1300px;
  padding-top:1.6rem;
  padding-bottom:4.5rem;
}

/* ---------------- Sidebar ---------------- */
[data-testid="stSidebar"]{
  background:linear-gradient(180deg,#0C1220 0%,#090D15 100%);
  border-right:1px solid var(--line);
}
[data-testid="stSidebar"] > div:first-child{ padding-top:1.5rem; }

.brand{ display:flex; align-items:center; gap:12px; padding:2px 4px 20px; }
.brand-mark{
  width:40px; height:40px; border-radius:12px; display:grid; place-items:center;
  background:linear-gradient(140deg,#7BEFD3,#8E86F7);
  color:#07131A; font-size:19px; font-weight:800;
  box-shadow:0 10px 26px rgba(111,227,196,.18);
}
.brand-name{
  font-family:'Instrument Serif', serif; font-size:23px; line-height:1;
  color:#F3F6FD; letter-spacing:.2px;
}
.brand-sub{
  font-family:'JetBrains Mono', monospace;
  font-size:9px; letter-spacing:1.8px; text-transform:uppercase;
  color:#6C7A93; margin-top:5px;
}

.side-card{
  border:1px solid var(--line);
  background:var(--panel);
  border-radius:14px;
  padding:14px 15px;
  margin:6px 0 14px;
}
.side-row{
  display:flex; justify-content:space-between; align-items:center;
  font-size:12px; color:#9BA8BF; padding:6px 0;
}
.side-row b{ font-weight:600; color:#D6DEEC; font-size:11px; letter-spacing:.4px; }
.dot{
  display:inline-block; width:6px; height:6px; border-radius:50%;
  background:var(--mint); margin-right:8px; box-shadow:0 0 9px rgba(111,227,196,.8);
}
.dot.off{ background:#6B7688; box-shadow:none; }

.side-title{
  font-family:'JetBrains Mono', monospace;
  font-size:9px; letter-spacing:1.8px; text-transform:uppercase;
  color:#6C7A93; margin:2px 0 6px;
}

/* ---------------- Hero ---------------- */
.hero{
  position:relative; overflow:hidden;
  border-radius:24px;
  border:1px solid var(--line-strong);
  background:
    linear-gradient(135deg, rgba(24,33,54,.92) 0%, rgba(16,23,38,.94) 55%, rgba(24,26,52,.90) 100%);
  padding:46px 48px 42px;
  margin-bottom:30px;
  box-shadow:0 30px 80px -30px rgba(0,0,0,.85);
}
.hero::before{
  content:"";
  position:absolute; width:420px; height:420px; border-radius:50%;
  right:-90px; top:-220px;
  border:1px solid rgba(111,227,196,.20);
  box-shadow:0 0 0 34px rgba(111,227,196,.035), 0 0 0 70px rgba(111,227,196,.02);
}
.hero::after{
  content:"";
  position:absolute; width:240px; height:240px; border-radius:50%;
  right:14%; bottom:-160px;
  background:rgba(142,134,247,.24); filter:blur(52px);
}
.hero-inner{ position:relative; z-index:1; max-width:760px; }

.eyebrow{
  display:inline-flex; align-items:center; gap:8px;
  font-family:'JetBrains Mono', monospace;
  font-size:9.5px; letter-spacing:2px; text-transform:uppercase;
  color:#8FE9D4;
  border:1px solid rgba(111,227,196,.28);
  background:rgba(111,227,196,.07);
  border-radius:999px; padding:7px 14px;
}

.hero h1{
  font-family:'Instrument Serif', serif;
  font-weight:400;
  font-size:clamp(34px, 4.2vw, 54px);
  line-height:1.06;
  letter-spacing:-.5px;
  color:#F6F8FF;
  margin:22px 0 16px;
}
.hero h1 em{ font-style:italic; color:#8FE9D4; }

.hero p{
  color:#A9B6CC; font-size:14.5px; line-height:1.75;
  max-width:600px; margin:0; font-weight:400;
}

.hero-chips{ margin-top:26px; display:flex; gap:9px; flex-wrap:wrap; }
.chip{
  font-family:'JetBrains Mono', monospace;
  font-size:10px; letter-spacing:.5px;
  color:#B9C5DA;
  background:rgba(255,255,255,.045);
  border:1px solid rgba(255,255,255,.075);
  border-radius:8px; padding:8px 12px;
}

/* ---------------- Section headers ---------------- */
.section{ margin:34px 0 16px; }
.section-kicker{
  font-family:'JetBrains Mono', monospace;
  font-size:9.5px; letter-spacing:2px; text-transform:uppercase;
  color:#6FE3C4; margin-bottom:8px;
}
.section-title{
  font-family:'Instrument Serif', serif;
  font-size:28px; font-weight:400; letter-spacing:-.2px;
  color:#F1F5FD; margin:0 0 4px;
}
.section-desc{ color:#8290A6; font-size:13px; margin:0; }

/* ---------------- Stat cards ---------------- */
.stat-grid{
  display:grid;
  grid-template-columns:repeat(auto-fit, minmax(190px, 1fr));
  gap:14px;
  margin:6px 0 4px;
}
.stat{
  border:1px solid var(--line);
  background:linear-gradient(160deg, rgba(255,255,255,.045), rgba(255,255,255,.015));
  border-radius:16px;
  padding:18px 18px 16px;
}
.stat-label{
  font-family:'JetBrains Mono', monospace;
  font-size:9px; letter-spacing:1.5px; text-transform:uppercase;
  color:#7A879D;
}
.stat-value{
  font-family:'Instrument Serif', serif;
  font-size:32px; line-height:1.1; color:#F2F6FE;
  margin-top:10px; letter-spacing:-.5px;
}
.stat-note{ font-size:10.5px; color:#63708A; margin-top:4px; }

/* ---------------- Panels ---------------- */
.panel{
  border:1px solid var(--line);
  background:linear-gradient(160deg, rgba(255,255,255,.04), rgba(255,255,255,.012));
  border-radius:18px;
  padding:20px 22px;
  margin:12px 0 16px;
}
.panel-eyebrow{
  font-family:'JetBrains Mono', monospace;
  font-size:9px; letter-spacing:1.6px; text-transform:uppercase;
  color:#6FE3C4; margin-bottom:9px;
}
.panel-title{
  font-family:'Instrument Serif', serif;
  font-size:24px; color:#F3F7FE; letter-spacing:-.2px;
}
.panel-desc{ color:#93A0B6; font-size:13px; line-height:1.6; margin-top:6px; }
.panel-meta{
  font-family:'JetBrains Mono', monospace;
  font-size:10.5px; color:#6E7C93; margin-top:10px; letter-spacing:.3px;
}

/* ---------------- Verdict ---------------- */
.verdict{
  border-radius:18px;
  padding:22px 24px;
  border:1px solid var(--line-strong);
  margin:6px 0 20px;
}
.verdict.risk{
  background:linear-gradient(135deg, rgba(240,138,138,.13), rgba(240,138,138,.04));
  border-color:rgba(240,138,138,.32);
}
.verdict.safe{
  background:linear-gradient(135deg, rgba(111,227,196,.13), rgba(111,227,196,.04));
  border-color:rgba(111,227,196,.32);
}
.verdict-row{
  display:flex; justify-content:space-between; align-items:baseline;
  gap:16px; flex-wrap:wrap;
}
.verdict-badge{
  font-family:'JetBrains Mono', monospace;
  font-size:10px; letter-spacing:1.8px; text-transform:uppercase;
  font-weight:500;
}
.verdict.risk .verdict-badge{ color:#F6A3A3; }
.verdict.safe .verdict-badge{ color:#8FEBD6; }
.verdict-pct{
  font-family:'Instrument Serif', serif;
  font-size:38px; line-height:1; color:#F5F9FF; letter-spacing:-1px;
}
.verdict-bar{
  height:5px; border-radius:99px; background:rgba(255,255,255,.08);
  margin:16px 0 10px; overflow:hidden;
}
.verdict-bar > span{
  display:block; height:100%; border-radius:99px;
  background:linear-gradient(90deg,#6FE3C4,#A78BFA);
}
.verdict.risk .verdict-bar > span{ background:linear-gradient(90deg,#F0B67F,#F08A8A); }
.verdict-caption{
  font-family:'JetBrains Mono', monospace;
  font-size:10px; letter-spacing:.6px; color:#8A97AC;
}

/* ---------------- Streamlit widgets ---------------- */


div[data-testid="stMetric"] {
    position: relative;
    overflow: hidden;
    min-height: 125px;
    padding: 20px 18px !important;
    border: 1px solid rgba(111, 227, 196, 0.16);
    border-radius: 16px;
    background: linear-gradient(
        145deg,
        rgba(111, 227, 196, 0.075),
        rgba(167, 139, 250, 0.055),
        rgba(255, 255, 255, 0.018)
    );
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.16);
    transition: all 0.25s ease;
}

div[data-testid="stMetric"]::before {
    content: "";
    position: absolute;
    top: 105px;
    left: 18px;
    right: 18px;
    height: 4px;
    border-radius: 10px;
    background: linear-gradient(90deg, #6FE3C4, #A78BFA);
    opacity: 0.8;
}

div[data-testid="stMetric"]:hover {
    transform: translateY(-4px);
    border-color: rgba(111, 227, 196, 0.4);
    box-shadow: 0 14px 30px rgba(0, 0, 0, 0.28);
}

div[data-testid="stMetricLabel"] p {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 9px !important;
    letter-spacing: 1.4px;
    text-transform: uppercase;
    color: #8998AE !important;
    font-weight: 500;
}

div[data-testid="stMetricValue"] {
    font-family: 'Instrument Serif', serif !important;
    font-size: 32px !important;
    font-weight: 400;
    color: #F2F6FE !important;
    margin-top: 12px;
}

div[data-testid="stMetricDelta"] {
    font-size: 11px;
}

.stButton > button, .stLinkButton > a{
  border-radius:10px;
  border:1px solid rgba(255,255,255,.16);
  background:rgba(255,255,255,.055);
  color:#E9EEF7;
  font-weight:500;
  font-size:13px;
  min-height:42px;
  padding:0 20px;
  transition:all .18s ease;
  box-shadow:none;
}
.stButton > button:hover, .stLinkButton > a:hover{
  background:rgba(255,255,255,.10);
  border-color:rgba(255,255,255,.30);
  color:#FFFFFF;
  transform:translateY(-1px);
}
.stButton > button[kind="primary"],
.stButton > button[data-testid="stBaseButton-primary"]{
  background:linear-gradient(110deg,#6FE3C4,#8E86F7);
  border:1px solid transparent;
  color:#06121A !important;
  font-weight:600;
}
.stButton > button[kind="primary"]:hover,
.stButton > button[data-testid="stBaseButton-primary"]:hover{
  filter:brightness(1.08);
  color:#06121A;
}

.stTextInput input, .stNumberInput input, [data-baseweb="select"] > div{
  background:rgba(255,255,255,.045) !important;
  color:#EAF0FA !important;
  border:1px solid rgba(255,255,255,.10) !important;
  border-radius:10px !important;
  font-size:13.5px !important;
}
.stTextInput input:focus, .stNumberInput input:focus{
  border-color:rgba(111,227,196,.55) !important;
  box-shadow:0 0 0 1px rgba(111,227,196,.35) !important;
}
.stTextInput label, .stNumberInput label, .stRadio label, .stSelectbox label{
  color:#98A5BB !important;
  font-size:12px !important;
  font-weight:500 !important;
}

div[data-testid="stTabs"]{ margin-bottom:6px; }
div[data-testid="stTabs"] button p{
  font-size:12.5px !important;
  font-weight:500 !important;
  letter-spacing:.2px;
}
div[data-testid="stTabs"] button{ color:#7E8BA1 !important; padding:12px 18px !important; }
div[data-testid="stTabs"] button[aria-selected="true"]{ color:#8FEBD6 !important; }
div[data-testid="stTabs"] [data-baseweb="tab-highlight"]{
  background:linear-gradient(90deg,#6FE3C4,#A78BFA) !important;
  height:2px !important;
}
div[data-testid="stTabs"] [data-baseweb="tab-border"]{ background:transparent !important; }

[data-testid="stDataFrame"]{
  border:1px solid var(--line);
  border-radius:14px;
  overflow:hidden;
}

.stAlert{ border-radius:12px; border:1px solid var(--line-strong); }

hr{ border-color:var(--line); }

.st-emotion-cache-1nodiy5:focus-within{ border-color:transparent !important}

.footnote{
  font-family:'JetBrains Mono', monospace;
  font-size:10px; letter-spacing:.5px;
  color:#5F6C82; line-height:1.9;
  border-top:1px solid var(--line);
  padding-top:18px;
}
footer{ visibility:hidden; }

# .st-emotion-cache-1xcqvn, .st-emotion-cache-1xcqvn:focus-within {max-width:fit-content !important}
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------
# Data + model
# ---------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    for path in DATA_CANDIDATES:
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:
                return pd.DataFrame()
    return pd.DataFrame()


model = load_model()
data = load_dataset()


def predict_status(values: dict):
    """Return predicted class and class probabilities using the trained model."""
    if model is None:
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH.name}. Place it beside streamlit_app.py."
        )
    row = pd.DataFrame(
        [{feature: values[feature] for feature in FEATURES}], columns=FEATURES
    )
    predicted = int(model.predict(row)[0])
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)
    abandoned_probability = (
        float(probabilities[classes.index(1)]) if 1 in classes else 0.0
    )
    active_probability = float(probabilities[classes.index(0)]) if 0 in classes else 0.0
    return predicted, active_probability, abandoned_probability


def days_ago(date_string: str) -> int:
    pushed = datetime.fromisoformat(date_string.replace("Z", "+00:00"))
    return max(0, (datetime.now(timezone.utc) - pushed).days)


def repo_to_features(repo: dict) -> dict:
    created = datetime.fromisoformat(repo["created_at"].replace("Z", "+00:00"))
    age = max(0, (datetime.now(timezone.utc) - created).days)
    return {
        "stars": int(repo.get("stargazers_count") or 0),
        "forks": int(repo.get("forks_count") or 0),
        "days_since_last_push": days_ago(repo["pushed_at"]),
        "repo_age_days": age,
        "open_issues": int(repo.get("open_issues_count") or 0),
    }


def github_search(query: str, token: str | None = None):
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        f"{GITHUB_API}/search/repositories",
        params={"q": query, "sort": "stars", "order": "desc", "per_page": 10},
        headers=headers,
        timeout=20,
    )
    if response.status_code == 403:
        raise RuntimeError(
            "GitHub API rate limit reached. Add a personal access token in the sidebar or try later."
        )
    response.raise_for_status()
    return response.json().get("items", [])


def github_get_repo(full_name: str, token: str | None = None):
    headers = {"Accept": "application/vnd.github+json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    response = requests.get(
        f"{GITHUB_API}/repos/{full_name}", headers=headers, timeout=20
    )
    if response.status_code == 404:
        raise ValueError("Repository not found. Enter it as owner/repository.")
    if response.status_code == 403:
        raise RuntimeError(
            "GitHub API rate limit reached. Add a personal access token in the sidebar or try later."
        )
    response.raise_for_status()
    return response.json()


def render_prediction(values: dict, repo: dict | None = None) -> None:
    predicted, active_prob, abandoned_prob = predict_status(values)
    is_risk = predicted == 1

    st.markdown("<hr style='margin:28px 0 22px'>", unsafe_allow_html=True)

    if repo:
        st.markdown(
            f"""
            <div class="panel">
              <div class="panel-eyebrow">Repository assessment</div>
              <div class="panel-title">{repo.get("full_name", "Repository")}</div>
              <div class="panel-desc">{repo.get("description") or "No description provided."}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    verdict_cls = "risk" if is_risk else "safe"
    verdict_label = "High abandonment risk" if is_risk else "Likely active"
    headline_pct = abandoned_prob if is_risk else active_prob
    bar_pct = max(0.0, min(1.0, abandoned_prob)) * 100

    st.markdown(
        f"""
        <div class="verdict {verdict_cls}">
          <div class="verdict-row">
            <span class="verdict-badge">{"⚠  " if is_risk else "✓  "}{verdict_label}</span>
            <span class="verdict-pct">{headline_pct:.1%}</span>
          </div>
          <div class="verdict-bar"><span style="width:{bar_pct:.1f}%"></span></div>
          <div class="verdict-caption">
            ABANDONMENT PROBABILITY · {abandoned_prob:.1%} &nbsp;·&nbsp; ACTIVITY PROBABILITY · {active_prob:.1%}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div class="section-kicker" style="margin-bottom:10px">Signals used by the model</div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stars", f"{int(values['stars']):,}")
    c2.metric("Forks", f"{int(values['forks']):,}")
    c3.metric("Open issues", f"{int(values['open_issues']):,}")
    c4.metric("Days since push", f"{int(values['days_since_last_push']):,}")
    c5.metric("Repo age", f"{int(values['repo_age_days']):,}d")

    if repo and repo.get("html_url"):
        st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
        st.link_button("Open repository on GitHub  ↗", repo["html_url"])

    st.caption(
        "This is a model estimate, not a definitive statement about project health. "
        "A quiet repository may be stable, complete, or intentionally maintained at a low frequency."
    )


def stat_card(label: str, value: str, note: str = "") -> str:
    return (
        f'<div class="stat">'
        f'<div class="stat-label">{label}</div>'
        f'<div class="stat-value">{value}</div>'
        f'<div class="stat-note">{note}</div>'
        f"</div>"
    )


# ---------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
          <div class="brand-mark">◈</div>
          <div>
            <div class="brand-name">RepoPulse</div>
            <div class="brand-sub">Repository Intelligence</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_ready = not data.empty
    model_ready = model is not None

    st.markdown(
        f"""
        <div class="side-title">System status</div>
        <div class="side-card">
          <div class="side-row">
            <span><i class="dot {"off" if not dataset_ready else ""}"></i>Dataset</span>
            <b>{"READY" if dataset_ready else "MISSING"}</b>
          </div>
          <div class="side-row">
            <span><i class="dot {"off" if not model_ready else ""}"></i>ML model</span>
            <b>{"READY" if model_ready else "MISSING"}</b>
          </div>
          <div class="side-row">
            <span><i class="dot"></i>GitHub API</span>
            <b>ONLINE</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="side-title">GitHub access</div>', unsafe_allow_html=True)
    st.caption(
        "A personal access token raises API rate limits. It is used only for this session."
    )
    github_token = st.text_input(
        "Personal access token",
        type="password",
        label_visibility="collapsed",
        placeholder="ghp_…  (optional)",
    )

    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    # st.caption("Python · Scikit-learn · Streamlit")


# ---------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="hero-inner">
        <div class="eyebrow">◈&nbsp;&nbsp;Open-source intelligence platform</div>
        <h1>See beyond the stars.<br><em>Understand</em> repository health.</h1>
        <p>
          Search any GitHub project, read its activity signals, and use a trained
          machine-learning model to estimate whether it may be drifting toward abandonment.
        </p>
        <div class="hero-chips">
          <span class="chip">ML-powered insights</span>
          <span class="chip">Dataset + live GitHub search</span>
          <span class="chip">Repository-level analysis</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not model_ready:
    st.error(
        "The trained model file could not be found. Keep "
        "`github_abandonment_model.pkl` in the same folder as `streamlit_app.py`."
    )

# ---------------------------------------------------------------------
# Dataset overview strip
# ---------------------------------------------------------------------
if not data.empty:
    total = len(data)
    abandoned_count = int(data["abandoned"].sum()) if "abandoned" in data else 0
    active_count = total - abandoned_count
    languages = data["language"].nunique() if "language" in data else 0

    cards = "".join(
        [
            stat_card(
                "Repositories indexed", f"{total:,}", "Rows in the training dataset"
            ),
            stat_card(
                "Classified active",
                f"{active_count:,}",
                "Pushed within the last 365 days",
            ),
            stat_card(
                "Classified abandoned", f"{abandoned_count:,}", "Archived or stale"
            ),
            stat_card("Languages", f"{languages:,}", "Distinct primary languages"),
        ]
    )
    st.markdown(f'<div class="stat-grid">{cards}</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------------
# Workspace
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="section">
      <div class="section-kicker">Workspace / Analysis</div>
      <div class="section-title">Repository intelligence</div>
      <p class="section-desc">Choose how you want to inspect a project.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

search_tab, manual_tab, overview_tab = st.tabs(
    ["Repository search", "Manual analysis", "Data explorer"]
)

# ---------------------------- Search ----------------------------
with search_tab:
    source = st.radio(
        "Search source",
        ["Project dataset", "Live GitHub"],
        horizontal=True,
        label_visibility="collapsed",
    )

    query = st.text_input(
        "Repository name or owner/repository",
        placeholder="e.g.  tensorflow   ·   microsoft/vscode   ·   https://github.com/psf/requests",
        key="repository_search",
    )

    if st.button("Search repositories", type="primary", key="search_btn"):
        if not query.strip():
            st.warning("Enter a repository name to search.")
        elif source == "Project dataset":
            if data.empty:
                st.error("Dataset CSV not found. Add `Dataset/github_processed.csv`.")
            else:
                q = query.strip().lower().removeprefix("https://github.com/").strip("/")
                mask = data["full_name"].astype(str).str.lower().str.contains(
                    q, na=False, regex=False
                ) | data["name"].astype(str).str.lower().str.contains(
                    q, na=False, regex=False
                )
                matches = (
                    data.loc[mask].copy().sort_values("stars", ascending=False).head(30)
                )
                st.session_state["dataset_matches"] = matches
                st.session_state["dataset_query"] = query.strip()
                st.session_state.pop("live_matches", None)
        else:
            try:
                with st.spinner("Searching GitHub…"):
                    matches = github_search(query.strip(), github_token or None)
                st.session_state["live_matches"] = matches
                st.session_state["live_query"] = query.strip()
                st.session_state.pop("dataset_matches", None)
            except Exception as exc:
                st.error(f"GitHub search failed: {exc}")

    # ---- dataset matches ----
    if "dataset_matches" in st.session_state:
        matches = st.session_state["dataset_matches"]
        st.markdown(
            f'<div class="panel-meta" style="margin-top:18px">'
            f"{len(matches)} MATCHING REPOSITORIES · DATASET</div>",
            unsafe_allow_html=True,
        )
        if matches.empty:
            st.info(
                "No repository matched that name in the dataset. Try **Live GitHub** search."
            )
        else:
            options = {
                f"{row['full_name']}   ·   ★ {int(row['stars']):,}": idx
                for idx, row in matches.iterrows()
            }
            selected_label = st.selectbox("Choose a repository", list(options.keys()))
            selected = matches.loc[options[selected_label]]

            st.markdown(
                f"""
                <div class="panel">
                  <div class="panel-eyebrow">Selected repository</div>
                  <div class="panel-title">{selected["full_name"]}</div>
                  <div class="panel-desc">{selected.get("description") or "No description available."}</div>
                  <div class="panel-meta">
                    {selected.get("language", "Unknown language")} &nbsp;·&nbsp;
                    {selected.get("license", "License not specified")}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button(
                "Assess selected repository", type="primary", key="assess_dataset"
            ):
                values = {f: int(selected[f]) for f in FEATURES}
                repo_info = {
                    "full_name": selected["full_name"],
                    "description": selected.get("description"),
                    "html_url": selected["html_url"],
                }
                render_prediction(values, repo_info)

    # ---- live matches ----
    if "live_matches" in st.session_state:
        matches = st.session_state["live_matches"]
        st.markdown(
            f'<div class="panel-meta" style="margin-top:18px">'
            f"{len(matches)} REPOSITORIES FOUND · LIVE GITHUB</div>",
            unsafe_allow_html=True,
        )
        if not matches:
            st.info("No public repositories found. Try a more specific name.")
        else:
            options = {
                f"{repo['full_name']}   ·   ★ {repo['stargazers_count']:,}": repo[
                    "full_name"
                ]
                for repo in matches
            }
            selected_label = st.selectbox(
                "Choose a GitHub repository",
                list(options.keys()),
                key="live_repo_choice",
            )
            selected_full_name = options[selected_label]
            chosen = next(r for r in matches if r["full_name"] == selected_full_name)

            st.markdown(
                f"""
                <div class="panel">
                  <div class="panel-eyebrow">Selected repository</div>
                  <div class="panel-title">{chosen["full_name"]}</div>
                  <div class="panel-desc">{chosen.get("description") or "No description available."}</div>
                  <div class="panel-meta">
                    {chosen.get("language") or "Unknown language"} &nbsp;·&nbsp;
                    ★ {chosen["stargazers_count"]:,} &nbsp;·&nbsp;
                    Forks {chosen["forks_count"]:,}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            if st.button("Fetch details & assess", type="primary", key="assess_live"):
                try:
                    with st.spinner("Fetching repository details…"):
                        repo = github_get_repo(selected_full_name, github_token or None)
                    if repo.get("archived"):
                        st.warning("GitHub marks this repository as **archived**.")
                    values = repo_to_features(repo)
                    render_prediction(values, repo)
                except Exception as exc:
                    st.error(f"Could not assess repository: {exc}")

# ---------------------------- Manual ----------------------------
with manual_tab:
    st.markdown(
        '<div class="section-kicker">Manual entry</div>'
        '<div class="section-title" style="font-size:23px">Enter repository metrics</div>'
        '<p class="section-desc">Use this when you already have the repository statistics.</p>',
        unsafe_allow_html=True,
    )

    with st.form("manual_prediction"):
        c1, c2 = st.columns(2)
        with c1:
            stars = st.number_input("Stars", min_value=0, value=500, step=10)
            forks = st.number_input("Forks", min_value=0, value=100, step=5)
            days_since_push = st.number_input(
                "Days since last push", min_value=0, value=30, step=1
            )
        with c2:
            repo_age = st.number_input(
                "Repository age (days)", min_value=0, value=365, step=30
            )
            open_issues = st.number_input("Open issues", min_value=0, value=10, step=1)

        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
        submitted = st.form_submit_button(
            "Assess repository", type="primary", use_container_width=True
        )

    if submitted:
        render_prediction(
            {
                "stars": stars,
                "forks": forks,
                "days_since_last_push": days_since_push,
                "repo_age_days": repo_age,
                "open_issues": open_issues,
            }
        )

# ---------------------------- Overview ----------------------------
with overview_tab:
    st.markdown(
        '<div class="section-kicker">Exploration</div>'
        '<div class="section-title" style="font-size:23px">What is inside the dataset?</div>'
        '<p class="section-desc">Aggregate signals and a searchable view of every repository.</p>',
        unsafe_allow_html=True,
    )

    if data.empty:
        st.warning("Dataset not found. Expected `Dataset/github_processed.csv`.")
    else:
        if "language" in data or "abandoned" in data:
            left, right = st.columns(2)
            with left:
                if "language" in data:
                    st.markdown("##### Top languages")
                    lang_counts = (
                        data["language"]
                        .replace("", "Unknown")
                        .fillna("Unknown")
                        .value_counts()
                        .head(10)
                    )
                    st.bar_chart(lang_counts, height=260)
            with right:
                if "abandoned" in data:
                    st.markdown("##### Repository status")
                    status_counts = (
                        data["abandoned"]
                        .map({0: "Active", 1: "Abandoned"})
                        .value_counts()
                    )
                    st.bar_chart(status_counts, height=260)

        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)
        st.markdown("##### Explore repositories")

        display_cols = [
            c
            for c in [
                "full_name",
                "language",
                "stars",
                "forks",
                "days_since_last_push",
                "abandoned",
                "html_url",
            ]
            if c in data
        ]
        st.dataframe(
            data[display_cols].sort_values("stars", ascending=False),
            use_container_width=True,
            hide_index=True,
            height=520,
        )

# ---------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------
st.markdown(
    """
    <div class="footnote">
      REPOPULSE &nbsp;·&nbsp; ESTIMATES ARE DERIVED FROM THE TRAINING DATASET AND MODEL.<br>
      ABANDONMENT IS CURRENTLY DEFINED AS <b>ARCHIVED</b> OR <b>NO PUSH FOR MORE THAN 365 DAYS</b>.
    </div>
    """,
    unsafe_allow_html=True,
)
