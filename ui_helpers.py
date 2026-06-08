"""
ui_helpers.py
EngageIQ — shared colour palette, plot layout constants, and utility functions.
Design system: flat, enterprise-grade (Intuit-style internal tooling).
"""

# ── Brand colour tokens ────────────────────────────────────────
# Primary   : #0066CC  (Intuit Blue)
# Background: #0C1017
# Surface   : #131B28
# Card      : #182030
# Border    : #1E2D42
# Text-1    : #E2E8F0
# Text-2    : #94A3B8
# Text-3    : #4A5568
# Success   : #16A34A
# Warning   : #B45309
# Danger    : #DC2626
# Info      : #0284C7

PALETTE = [
    '#2563EB',  # blue-600     – primary series
    '#16A34A',  # green-600    – growth / success
    '#B45309',  # amber-700    – action / streak
    '#DC2626',  # red-600      – risk / loss
    '#7C3AED',  # violet-600   – engagement
    '#0284C7',  # sky-600      – referral
    '#0F766E',  # teal-700     – loyalty / tier
    '#9333EA',  # purple-600   – persona
    '#C2410C',  # orange-700   – clicks
    '#0E7490',  # cyan-700     – share
]

PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='#131B28',
    font=dict(color='#94A3B8', family='Inter', size=11),
    margin=dict(l=12, r=12, t=36, b=12),
    legend=dict(
        bgcolor='#182030',
        bordercolor='#1E2D42',
        borderwidth=1,
        font_size=10,
    ),
)

# ── Flat enterprise dark-theme CSS ────────────────────────────
DARK_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

/* ── Base ─────────────────────────────────────── */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    -webkit-font-smoothing: antialiased;
}

/* ── App shell ────────────────────────────────── */
.stApp { background: #0C1017; }
.main .block-container {
    padding: 1.4rem 2rem 3rem;
    max-width: 1440px;
}

/* ── Sidebar ──────────────────────────────────── */
section[data-testid="stSidebar"] {
    background: #0E141F;
    border-right: 1px solid #1E2D42;
}
section[data-testid="stSidebar"] .block-container {
    padding: 0.75rem 1rem;
}

/* Sidebar labels */
section[data-testid="stSidebar"] label {
    font-size: .75rem !important;
    font-weight: 600 !important;
    color: #64748B !important;
    text-transform: uppercase;
    letter-spacing: .05em;
}

/* ── Metric cards ─────────────────────────────── */
[data-testid="metric-container"] {
    background: #131B28;
    border: 1px solid #1E2D42;
    border-radius: 8px;
    padding: 16px 18px;
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: .70rem !important;
    font-weight: 700 !important;
    text-transform: uppercase;
    letter-spacing: .07em;
    color: #64748B !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.6rem !important;
    font-weight: 700 !important;
    color: #E2E8F0 !important;
    letter-spacing: -.02em;
    line-height: 1.2;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: .72rem !important;
    font-weight: 500 !important;
}

/* ── Tabs ─────────────────────────────────────── */
.stTabs [data-baseweb="tab-list"] {
    background: #0E141F;
    border-radius: 6px;
    padding: 3px;
    gap: 2px;
    border: 1px solid #1E2D42;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 5px;
    color: #64748B;
    font-weight: 500;
    font-size: .80rem;
    padding: 7px 16px;
}
.stTabs [data-baseweb="tab"]:hover {
    color: #CBD5E1;
    background: #182030;
}
.stTabs [aria-selected="true"] {
    background: #0066CC !important;
    color: #ffffff !important;
    font-weight: 600 !important;
}

/* ── Expanders ────────────────────────────────── */
.streamlit-expanderHeader {
    background: #131B28 !important;
    border: 1px solid #1E2D42 !important;
    border-radius: 6px !important;
    color: #CBD5E1 !important;
    font-weight: 600 !important;
    font-size: .82rem !important;
}
.streamlit-expanderHeader:hover {
    background: #182030 !important;
}

/* ── Sliders ──────────────────────────────────── */
.stSlider [data-baseweb="slider"] { padding: 2px 0; }

/* ── Buttons ──────────────────────────────────── */
.stButton > button {
    background: #0066CC;
    color: #ffffff;
    border: none;
    border-radius: 6px;
    font-weight: 600;
    font-size: .82rem;
    letter-spacing: .01em;
    padding: 9px 18px;
}
.stButton > button:hover {
    background: #0052A3;
    color: #ffffff;
}
.stButton > button:active {
    background: #004080;
}

/* ── Inputs ───────────────────────────────────── */
[data-testid="stSelectbox"] > div > div {
    border-color: #1E2D42 !important;
    border-radius: 6px !important;
    background: #131B28 !important;
    color: #E2E8F0 !important;
}
[data-testid="stNumberInput"] input {
    border-color: #1E2D42 !important;
    border-radius: 6px !important;
    background: #131B28 !important;
    color: #E2E8F0 !important;
}
input:focus, select:focus {
    border-color: #0066CC !important;
    outline: none !important;
    box-shadow: 0 0 0 2px rgba(0,102,204,0.2) !important;
}

/* ── Dataframes ───────────────────────────────── */
.stDataFrame {
    border-radius: 6px;
    overflow: hidden;
    border: 1px solid #1E2D42;
}

/* ── Divider ──────────────────────────────────── */
hr { border-color: #1E2D42 !important; }

/* ── Typography ───────────────────────────────── */
h1 {
    color: #E2E8F0;
    font-weight: 700;
    letter-spacing: -.025em;
    font-size: 1.6rem !important;
}
h2 {
    color: #CBD5E1;
    font-weight: 600;
    font-size: 1.05rem !important;
    letter-spacing: -.01em;
    border-bottom: 1px solid #1E2D42;
    padding-bottom: 6px;
    margin-bottom: 12px !important;
}
h3 {
    color: #94A3B8;
    font-weight: 600;
    font-size: .9rem !important;
    text-transform: uppercase;
    letter-spacing: .06em;
}

/* ── Score / status badges ────────────────────── */
.eq-good  { color: #16A34A; font-weight: 600; }
.eq-ok    { color: #B45309; font-weight: 600; }
.eq-bad   { color: #DC2626; font-weight: 600; }

/* ── Insight / callout boxes ──────────────────── */
.insight-box {
    background: #131B28;
    border: 1px solid #1E2D42;
    border-left: 3px solid #0066CC;
    border-radius: 6px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: .85rem;
    color: #94A3B8;
    line-height: 1.55;
}

/* ── Alerts ───────────────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 6px !important;
}

/* ── Captions ─────────────────────────────────── */
small, .stCaption p {
    color: #4A5568 !important;
    font-size: .75rem !important;
}
</style>
"""


def axis_style() -> dict:
    """Flat Plotly axis styling — enterprise internal tool."""
    return dict(
        gridcolor='#1E2D42',
        linecolor='#253347',
        zerolinecolor='#1E2D42',
        tickfont=dict(color='#4A5568', size=10),
    )


def rgba(hex_color: str, alpha: float = 0.8) -> str:
    """Convert a 6-char hex color string to Plotly-safe rgba()."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


def fmt_n(v) -> str:
    """Format a large number as K / M shorthand."""
    if v >= 1_000_000:
        return f"{v / 1_000_000:.1f}M"
    if v >= 1_000:
        return f"{v / 1_000:.1f}K"
    return str(int(v))


def fairness_badge(score) -> str:
    if score >= 75:
        return f"🟢 {score:.0f}/100"
    if score >= 50:
        return f"🟡 {score:.0f}/100"
    return f"🔴 {score:.0f}/100"


def score_color(score) -> str:
    if score >= 75:
        return "#16A34A"
    if score >= 50:
        return "#B45309"
    return "#DC2626"
