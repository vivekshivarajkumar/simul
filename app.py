"""
app.py
Movie Campaign Simulation — Streamlit Dashboard
All parameters editable via sidebar. Six analysis tabs.
"""

import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from simulation import (
    SimConfig, simulate, simulate_all_scenarios,
    SEG_NAMES, SEG_COLORS, PERSONA_NAMES, PERSONA_COLORS,
    PRIZES, TIER_COLORS, gini_coefficient, lorenz_curve,
)
import db as db_layer
import journey_story

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="🎬 Movie Campaign Simulator",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium dark theme ────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* Main background */
.stApp { background: #080b14; }
.main .block-container { padding: 1.5rem 2rem 3rem; }

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #0e1320;
    border-right: 1px solid rgba(99,130,255,.15);
}
section[data-testid="stSidebar"] .block-container { padding: 1rem; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #121929;
    border: 1px solid rgba(99,130,255,.15);
    border-radius: 12px;
    padding: 16px;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: #0e1320;
    border-radius: 10px;
    padding: 4px;
    gap: 4px;
    border: 1px solid rgba(99,130,255,.12);
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    border-radius: 7px;
    color: #8a96b0;
    font-weight: 600;
    font-size: .82rem;
    padding: 8px 16px;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #6381ff, #a78bfa) !important;
    color: white !important;
}

/* Expanders */
.streamlit-expanderHeader {
    background: #121929 !important;
    border: 1px solid rgba(99,130,255,.12) !important;
    border-radius: 8px !important;
    color: #e8edf5 !important;
    font-weight: 600 !important;
}

/* Sliders */
.stSlider [data-baseweb="slider"] { padding: 0; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #6381ff, #a78bfa);
    color: white; border: none; border-radius: 8px;
    font-weight: 700; letter-spacing: .3px;
    transition: opacity .2s;
}
.stButton > button:hover { opacity: .88; }

/* Dataframe */
.stDataFrame { border-radius: 10px; overflow: hidden; }

/* Headers */
h1 { background: linear-gradient(135deg, #6381ff, #a78bfa);
     -webkit-background-clip: text; -webkit-text-fill-color: transparent;
     font-weight: 800; }
h2, h3 { color: #e8edf5; }

/* Score badges */
.fair-score-good  { color: #10d9a0; font-weight: 700; }
.fair-score-ok    { color: #f59e0b; font-weight: 700; }
.fair-score-bad   { color: #fb7185; font-weight: 700; }

/* Info boxes */
.insight-box {
    background: rgba(99,129,255,.08);
    border: 1px solid rgba(99,129,255,.2);
    border-radius: 10px;
    padding: 14px 18px;
    margin: 8px 0;
}
</style>
""", unsafe_allow_html=True)

# ── Colour palette ────────────────────────────────────────────
PALETTE = ['#6381ff','#10d9a0','#f59e0b','#fb7185','#a78bfa',
           '#38bdf8','#c084fc','#34d399','#fbbf24','#f472b6']

PLOT_LAYOUT = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(18,25,41,0.6)',
    font=dict(color='#8a96b0', family='Inter', size=11),
    margin=dict(l=8, r=8, t=36, b=8),
    legend=dict(bgcolor='rgba(0,0,0,0)', bordercolor='rgba(99,130,255,.2)',
                borderwidth=1, font_size=10),
)


def axis_style():
    return dict(
        gridcolor='rgba(99,130,255,0.1)',
        linecolor='rgba(99,130,255,0.2)',
        zerolinecolor='rgba(99,130,255,0.15)',
    )


def rgba(hex_color: str, alpha: float = 0.8) -> str:
    """Convert a 6-char hex color to an rgba() string safe for Plotly."""
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f'rgba({r},{g},{b},{alpha})'


# ── Sidebar: all editable parameters ─────────────────────────
with st.sidebar:
    st.markdown("## 🎬 Campaign Simulator")
    st.caption("Adjust any value → simulation re-runs instantly")
    st.divider()

    with st.expander("📊 Campaign Settings", expanded=True):
        # ── Seed Users: slider + editable field kept in sync ──
        if 'seed_users_val' not in st.session_state:
            st.session_state['seed_users_val'] = 10_000

        su_col1, su_col2 = st.columns([2.2, 1])
        with su_col1:
            su_slider = st.slider(
                "Seed Users (paid installs)",
                min_value=1, max_value=1_00_000,
                value=st.session_state['seed_users_val'],
                step=1_000,
                key='su_slider',
            )
        with su_col2:
            su_input = st.number_input(
                "Exact count",
                min_value=1, max_value=1_00_000,
                value=st.session_state['seed_users_val'],
                step=500,
                key='su_input',
            )
        # Whichever changed last wins
        if su_slider != st.session_state['seed_users_val']:
            st.session_state['seed_users_val'] = su_slider
        elif su_input != st.session_state['seed_users_val']:
            st.session_state['seed_users_val'] = su_input
        seed_users = st.session_state['seed_users_val']

        lakh_txt = (f"{seed_users/1_00_000:.2f}L" if seed_users >= 1_000
                    else str(seed_users))
        st.caption(f"≈ **{lakh_txt}** users · "
                   f"Estimated reach at K=1.5: **{seed_users * 1.5:,.0f}**")

        campaign_days = st.slider("Campaign Duration (days)", 30, 120, 90, 15)
        scenario      = st.selectbox("Scenario", ["Pessimistic", "Realistic", "Optimistic"], index=1)
        rand_seed     = st.number_input("Random Seed", 1, 99999, 42, 1)

    # ── Scenario Fine-Tuning (pre-filled from selected scenario) ──
    from simulation import ScenarioParams, SCENARIO_PARAMS as _SP
    _def = _SP[scenario]   # default params for selected scenario
    # Always start with scenario defaults; overridden inside expander if user changes sliders
    custom_sp = ScenarioParams(
        login_mult=_def.login_mult,     ref_mult=_def.ref_mult,
        content_mult=_def.content_mult, share_mult=_def.share_mult,
        click_mult=_def.click_mult,     tier_rate_mult=_def.tier_rate_mult,
        seg_shares=_def.seg_shares.copy(),
    )


    with st.expander("🎛️ Scenario Fine-Tuning", expanded=False):
        st.caption(
            f"Sliders pre-filled with **{scenario}** defaults. "
            "Adjust any to override."
        )

        ft1, ft2 = st.columns(2)
        with ft1:
            sc_login   = st.slider("Login Rate (×)",       0.1, 3.0, float(_def.login_mult),   0.05,
                                   help="Multiplier on daily login probability")
            sc_ref     = st.slider("Referral Conversion (×)", 0.1, 3.0, float(_def.ref_mult),  0.05,
                                   help="Multiplier on referral-to-install conversion")
            sc_content = st.slider("Content Watch (×)",    0.1, 3.0, float(_def.content_mult), 0.05,
                                   help="Trailer & teaser watch probability multiplier")
        with ft2:
            sc_share   = st.slider("Share Rate (×)",       0.1, 3.0, float(_def.share_mult),   0.05,
                                   help="How often users share content")
            sc_clicks  = st.slider("Clicks per Share (×)", 0.1, 3.0, float(_def.click_mult),   0.05,
                                   help="Scales the persona click range")
            sc_tier    = st.slider("Tier Upgrade Speed (×)", 0.1, 3.0, float(_def.tier_rate_mult), 0.05,
                                   help="How quickly eligible users burn pts for tier")

        st.markdown("**Audience Mix** (will be normalised to 100%)")
        mx1, mx2, mx3, mx4, mx5 = st.columns(5)
        def_mix = (_def.seg_shares * 100).tolist()
        sm_sf = mx1.number_input("Super Fan %", 0.0, 100.0, round(def_mix[0], 1), 0.5)
        sm_en = mx2.number_input("Engaged %",   0.0, 100.0, round(def_mix[1], 1), 0.5)
        sm_ca = mx3.number_input("Casual %",    0.0, 100.0, round(def_mix[2], 1), 0.5)
        sm_pa = mx4.number_input("Passive %",   0.0, 100.0, round(def_mix[3], 1), 0.5)
        sm_do = mx5.number_input("Dormant %",   0.0, 100.0, round(def_mix[4], 1), 0.5)
        raw_mix = np.array([sm_sf, sm_en, sm_ca, sm_pa, sm_do], dtype=float)
        raw_mix = np.clip(raw_mix, 0.001, None)
        norm_mix = raw_mix / raw_mix.sum()
        st.caption(
            f"Normalised: Super Fan {norm_mix[0]*100:.1f}% · "
            f"Engaged {norm_mix[1]*100:.1f}% · Casual {norm_mix[2]*100:.1f}% · "
            f"Passive {norm_mix[3]*100:.1f}% · Dormant {norm_mix[4]*100:.1f}%"
        )

        # Build the custom ScenarioParams from sliders
        custom_sp = ScenarioParams(
            login_mult=sc_login,   ref_mult=sc_ref,
            content_mult=sc_content, share_mult=sc_share,
            click_mult=sc_clicks,  tier_rate_mult=sc_tier,
            seg_shares=norm_mix,
        )

        # Quick comparison table (no nested expander — Streamlit doesn't allow it)
        st.markdown("**📋 Your settings vs. scenario defaults**")
        import pandas as _pd2
        comp = _pd2.DataFrame({
            'Parameter':    ['Login ×', 'Referral ×', 'Content ×', 'Share ×', 'Clicks ×', 'Tier Speed ×'],
            'Pessimistic':  [0.60, 0.40, 0.50, 0.50, 0.60, 0.60],
            'Realistic':    [1.00, 1.00, 1.00, 1.00, 1.00, 1.00],
            'Optimistic':   [1.30, 1.50, 1.40, 1.60, 1.50, 1.30],
            'Your Setting': [sc_login, sc_ref, sc_content, sc_share, sc_clicks, sc_tier],
        })
        st.dataframe(comp, use_container_width=True, hide_index=True)


    with st.expander("⚡ Action Points"):
        pts_push       = st.slider("Push Notification (one-time)", 0, 500, 50, 10)
        pts_login      = st.slider("Daily Login",                  10, 500, 100, 10)
        pts_trailer    = st.slider("Watch Full Trailer",           50, 1000, 250, 25)
        pts_teaser     = st.slider("Watch Teaser",                 50, 1000, 250, 25)
        pts_share      = st.slider("Share Content (per share)",    5, 200, 30, 5)
        pts_referral   = st.slider("Referral Bonus (each party)",  50, 1000, 200, 25)

    with st.expander("🌀 Streak Bonuses"):
        pts_s7  = st.slider("7-Day Streak Bonus",   0, 5_000, 500, 100)
        pts_s15 = st.slider("15-Day Streak Bonus",  0, 10_000, 1_500, 250)
        pts_s30 = st.slider("30-Day Streak Bonus",  0, 20_000, 5_000, 500)

    with st.expander("🔗 Click Points (per click on shared link)"):
        pts_click_tr   = st.slider("Trailer Link Click",  5, 200, 50, 5)
        pts_click_ts   = st.slider("Teaser Link Click",   5, 150, 30, 5)
        pts_click_po   = st.slider("Poster Link Click",   1, 100, 15, 5)
        pts_click_pr   = st.slider("Promo Link Click",    1, 100, 20, 5)

    with st.expander("🤝 Referral Settings"):
        st.caption(
            "📌 Points are awarded **only on successful app install**, "
            "not on referral link clicks. "
            "The slider below sets what % of referral link recipients actually install."
        )
        ref_conv = st.slider(
            "Referral → Install Rate (%)",
            min_value=10, max_value=90, value=50, step=5,
            help="Out of everyone who receives a referral link, what % actually installs the app? "
                 "Points (200 each) go to BOTH parties only on confirmed install.",
        ) / 100

    with st.expander("🎟️ Prize Thresholds (pts to enter raffle)"):
        st.caption("Higher threshold = fewer eligible users = rarer prize")
        th_ask_crew   = st.slider("Ask the Crew",          500,  5_000,  2_000, 250)
        th_tshirt     = st.slider("T-Shirt (Round 1)",     250,  5_000,  1_000, 250)
        th_screening  = st.slider("Private Screening",     500,  8_000,  3_000, 250)
        th_success    = st.slider("Success Party",         500,  8_000,  3_000, 250)
        th_meet       = st.slider("Meet & Greet",          1_000, 10_000, 4_000, 500)
        th_audio      = st.slider("Audio Launch",          1_000, 10_000, 5_000, 500)
        th_hoodie     = st.slider("Hoodie (Round 2)",      1_000, 10_000, 3_000, 500)
        th_premiere   = st.slider("Exclusive Premiere",    1_000, 15_000, 6_000, 500)
        th_signed_box = st.slider("Signed Merch Box (R3)", 2_000, 15_000, 6_000, 500)
        th_shoot      = st.slider("Shooting Spot Visit",   2_000, 20_000, 8_000, 500)

    with st.expander("🏆 Prize Winner Counts"):
        win_ask_crew  = st.slider("Ask the Crew",          10,  500, 200, 10)
        win_tshirt    = st.slider("T-Shirt",               100, 3000, 1000, 100)
        win_screening = st.slider("Private Screening",     10,  500, 100, 10)
        win_success   = st.slider("Success Party",         10,  500, 50, 10)
        win_meet      = st.slider("Meet & Greet",          10,  500, 200, 10)
        win_audio     = st.slider("Audio Launch",          10,  500, 50, 10)
        win_hoodie    = st.slider("Hoodie",                50,  2000, 500, 50)
        win_premiere  = st.slider("Exclusive Premiere",    5,   200, 50, 5)
        win_signed    = st.slider("Signed Merch Box",      10,  500, 100, 10)
        win_shoot     = st.slider("Shooting Spot",         1,   50,  10, 1)

    with st.expander("🎮 Gamer / Abuse Settings"):
        gamer_pct  = st.slider("% of Users Gaming the System", 0, 20, 2, 1) / 100
        gamer_mult = st.slider("Click Multiplier for Gamers",  1, 50, 10, 1)

    with st.expander("🥈 Loyalty Tier System"):
        st.caption(
            "Users **burn** points to unlock tiers permanently. "
            "Each tier costs MORE on top of the previous one."
        )
        st.markdown(
            "<div style='font-size:.78rem;color:#8a96b0;margin-bottom:8px'>"
            "None → 🥈 Silver: burn <b>X</b> pts &nbsp;|&nbsp; "
            "Silver → 🥇 Gold: burn <b>Y</b> more &nbsp;|&nbsp; "
            "Gold → 💎 Platinum: burn <b>Z</b> more</div>",
            unsafe_allow_html=True,
        )
        tier_silver_cost   = st.slider("🥈 Silver Burn Cost (pts)",    500,  10_000, 2_500, 250)
        tier_gold_cost     = st.slider("🥇 Gold Burn Cost (pts)",      500,  15_000, 4_000, 250)
        tier_platinum_cost = st.slider("💎 Platinum Burn Cost (pts)",   500,  20_000, 5_000, 500)
        tier_upgrade_rate  = st.slider("Daily Upgrade Adoption (%)", 10, 100, 50, 5,
            help="% of eligible users who actually choose to upgrade each day") / 100
        st.caption(
            f"Total pts to reach Platinum: "
            f"**{tier_silver_cost + tier_gold_cost + tier_platinum_cost:,}** "
            f"({tier_silver_cost:,} + {tier_gold_cost:,} + {tier_platinum_cost:,})"
        )

    st.divider()
    run_compare = st.button("🔄 Compare All 3 Scenarios", use_container_width=True)
    st.divider()
    save_to_db  = st.button("💾 Save Run to SQLite DB",   use_container_width=True)
    if 'last_run_id' in st.session_state:
        st.caption(f"Last saved run_id: **{st.session_state['last_run_id']}**")

# ── Build config ──────────────────────────────────────────────
cfg = SimConfig(
    seed_users=seed_users, campaign_days=campaign_days,
    random_seed=rand_seed, scenario=scenario,
    pts_push_notif=pts_push, pts_daily_login=pts_login,
    pts_watch_trailer=pts_trailer, pts_watch_teaser=pts_teaser,
    pts_share_content=pts_share, pts_referral_each=pts_referral,
    pts_streak_7=pts_s7, pts_streak_15=pts_s15, pts_streak_30=pts_s30,
    pts_click_trailer=pts_click_tr, pts_click_teaser=pts_click_ts,
    pts_click_poster=pts_click_po, pts_click_promo=pts_click_pr,
    referral_conv_rate=ref_conv,
    thresh_shooting_spot=th_shoot,     thresh_audio_launch=th_audio,
    thresh_meet_greet=th_meet,         thresh_premiere=th_premiere,
    thresh_private_screening=th_screening, thresh_success_party=th_success,
    thresh_ask_crew=th_ask_crew,       thresh_tshirt=th_tshirt,
    thresh_hoodie=th_hoodie,           thresh_signed_box=th_signed_box,
    win_shooting_spot=win_shoot,       win_audio_launch=win_audio,
    win_meet_greet=win_meet,           win_premiere=win_premiere,
    win_private_screening=win_screening, win_success_party=win_success,
    win_ask_crew=win_ask_crew,         win_tshirt=win_tshirt,
    win_hoodie=win_hoodie,             win_signed_box=win_signed,
    gamer_pct=gamer_pct, gamer_click_multiplier=gamer_mult,
    tier_silver_cost=tier_silver_cost, tier_gold_cost=tier_gold_cost,
    tier_platinum_cost=tier_platinum_cost, tier_upgrade_rate=tier_upgrade_rate,
    scenario_params_override=custom_sp,
)


# ── Cached simulation ─────────────────────────────────────────
@st.cache_data(show_spinner="⚡ Simulating 10K users…")
def run_cached(**kwargs):
    c = SimConfig(**kwargs)
    return simulate(c)


@st.cache_data(show_spinner="⚡ Running 3 scenarios…")
def run_scenarios(**kwargs):
    c = SimConfig(**kwargs)
    return simulate_all_scenarios(c)


res = run_cached(**vars(cfg))

users_df        = res['users_df']
daily_df        = res['daily_df']
raffle_df       = res['raffle_df']
weekly_lb       = res['weekly_lb']
monthly_lb      = res['monthly_lb']
alltime_lb      = res['alltime_lb']
fairness        = res['fairness']
ref_gen         = res['ref_gen_df']
events_df       = res['events_df']
referrer_series = res['referrer_series']
N               = res['n_total']
kf              = res['k_factor']


# ── Helpers ───────────────────────────────────────────────────
def fmt_n(v):
    if v >= 1_000_000: return f"{v/1_000_000:.1f}M"
    if v >= 1_000:     return f"{v/1_000:.1f}K"
    return str(int(v))

def fairness_badge(score):
    if score >= 75: return f"🟢 {score:.0f}/100"
    if score >= 50: return f"🟡 {score:.0f}/100"
    return f"🔴 {score:.0f}/100"

def score_color(score):
    if score >= 75: return "#10d9a0"
    if score >= 50: return "#f59e0b"
    return "#fb7185"


# ── Header ────────────────────────────────────────────────────
st.title("🎬 Movie Campaign Simulation Dashboard")
st.caption(
    f"**{scenario}** scenario · {seed_users:,} seed users · "
    f"{campaign_days}-day campaign · "
    f"K-factor: **{kf}** · Total users by end: **{fmt_n(N)}**"
)

# ── 7 Tabs ────────────────────────────────────────────────────
t1, t2, t3, t4, t5, t6, t7 = st.tabs([
    "🏠 Overview",
    "📈 Viral Growth",
    "🎯 Points Engine",
    "🎟️ Prize Funnel & Fairness",
    "🏆 Leaderboard",
    "💰 Budget & ROI",
    "🔍 User Journey",
])


# ════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ════════════════════════════════════════════════════════════
with t1:
    # KPI row
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    total_pts_sum = users_df['total_pts'].sum()
    avg_pts       = users_df['total_pts'].mean()
    pct_2k        = (users_df['total_pts'] >= 2000).mean() * 100
    pct_5k        = (users_df['total_pts'] >= 5000).mean() * 100

    k1.metric("👥 Total Users", fmt_n(N), f"+{fmt_n(N - seed_users)} referrals")
    k2.metric("⚡ Total Points", fmt_n(int(total_pts_sum)))
    k3.metric("📊 Avg Points / User", f"{avg_pts:,.0f}")
    k4.metric("🎟️ Eligible (≥2K pts)", f"{pct_2k:.1f}%")
    k5.metric("🏅 Eligible (≥5K pts)", f"{pct_5k:.1f}%")
    k6.metric("🔗 K-Factor", f"{kf:.2f}", "viral coefficient")

    st.divider()

    # Health check + scenario growth side by side
    col_health, col_growth = st.columns([1, 1.6])

    with col_health:
        st.subheader("📋 Prize Fairness Health Check")
        for _, row in raffle_df.iterrows():
            sc   = row['fairness_score']
            col  = score_color(sc)
            icon = "🟢" if sc >= 75 else ("🟡" if sc >= 50 else "🔴")
            elig = row['eligible_pct']
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;align-items:center;"
                f"background:rgba(99,129,255,.06);border-radius:8px;padding:8px 12px;margin:4px 0;"
                f"border-left:3px solid {col}'>"
                f"<span style='font-size:.82rem'>{row['prize']}</span>"
                f"<span style='font-size:.78rem;color:{col};font-weight:700'>"
                f"{icon} {sc:.0f}/100 &nbsp;·&nbsp; {elig:.0f}% eligible</span>"
                f"</div>",
                unsafe_allow_html=True,
            )
        st.caption(f"Overall fairness: **{fairness['avg_fairness_score']}/100** · "
                   f"Worst: {fairness['worst_prize']}")

    with col_growth:
        st.subheader("📈 User Growth Over 90 Days")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_df['day'], y=daily_df['cum_users'],
            mode='lines', name=scenario,
            line=dict(color='#6381ff', width=2.5),
            fill='tozeroy', fillcolor='rgba(99,129,255,0.08)',
        ))
        fig.add_hline(y=seed_users, line_dash='dot', line_color='rgba(255,255,255,.3)',
                      annotation_text="Seed Users", annotation_font_color='#8a96b0')
        fig.update_layout(**PLOT_LAYOUT, height=320,
                          xaxis=dict(title="Day", **axis_style()),
                          yaxis=dict(title="Total Users", **axis_style()))
        st.plotly_chart(fig, use_container_width=True)

    # Points distribution — redesigned as dual panel
    st.subheader("📊 Points Distribution — Can Users Reach Thresholds?")

    dist_col, elig_col = st.columns([1.4, 1])

    with dist_col:
        pts_arr = users_df['total_pts']
        pts_pos = pts_arr[pts_arr > 10]   # skip zero-pt inert users

        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=pts_pos, nbinsx=70,
            marker_color='#6381ff', opacity=0.75,
            marker_line_width=0, name='Users',
        ))

        # Shaded bands between consecutive thresholds
        band_data = [
            (th_tshirt,     th_ask_crew,   'rgba(56,189,248,0.07)'),
            (th_ask_crew,   th_screening,  'rgba(52,211,153,0.07)'),
            (th_screening,  th_premiere,   'rgba(245,158,11,0.07)'),
            (th_premiere,   th_shoot,      'rgba(192,132,252,0.09)'),
        ]
        for x0, x1, fc in band_data:
            fig2.add_vrect(x0=x0, x1=x1, fillcolor=fc, line_width=0)

        # Threshold lines with label below the bar
        all_tlines = [
            (th_tshirt,     '#38bdf8', f'T-Shirt\n{th_tshirt:,}'),
            (th_ask_crew,   '#34d399', f'Ask Crew\n{th_ask_crew:,}'),
            (th_screening,  '#f59e0b', f'Screening\n{th_screening:,}'),
            (th_hoodie,     '#a78bfa', f'Hoodie\n{th_hoodie:,}'),
            (th_premiere,   '#fb7185', f'Premiere\n{th_premiere:,}'),
            (th_shoot,      '#c084fc', f'Shoot Spot\n{th_shoot:,}'),
        ]
        for tv, tc, tl in all_tlines:
            fig2.add_vline(x=tv, line_color=tc, line_dash='dot', line_width=1.8,
                           annotation_text=tl,
                           annotation_font=dict(color=tc, size=8),
                           annotation_position='top right')

        # Median reference line
        med = float(pts_pos.median())
        fig2.add_vline(x=med, line_color='rgba(255,255,255,0.4)',
                       line_dash='solid', line_width=1,
                       annotation_text=f'Median\n{med:,.0f}',
                       annotation_font=dict(color='#8a96b0', size=8),
                       annotation_position='top left')

        fig2.update_layout(
            **PLOT_LAYOUT, height=340,
            title='User Point Distribution (log scale — spreads the tail)',
            xaxis=dict(title='Total Points', type='log', tickformat=',d', **axis_style()),
            yaxis=dict(title='# Users', **axis_style()),
            bargap=0.02, showlegend=False,
        )
        st.plotly_chart(fig2, use_container_width=True)
        st.caption("⚠️ Log scale: each gridline is 10× the previous. Shaded zones = eligible tiers.")

    with elig_col:
        # Prize eligibility bar chart — directly answers 'can users reach these?'
        prize_rows = [
            (th_tshirt,     win_tshirt,    '\ud83d\udc55 T-Shirt',         '#38bdf8'),
            (th_ask_crew,   win_ask_crew,  '\ud83c\udfa4 Ask the Crew',    '#34d399'),
            (th_hoodie,     win_hoodie,    '\ud83e\udde5 Hoodie',          '#a78bfa'),
            (th_screening,  win_screening, '\ud83c\udfac Priv. Screening', '#f59e0b'),
            (th_success,    win_success,   '\ud83e\udd42 Success Party',   '#fbbf24'),
            (th_meet,       win_meet,      '\ud83e� Meet & Greet',     '#fb7185'),
            (th_audio,      win_audio,     '\ud83c\udfa4 Audio Launch',    '#f472b6'),
            (th_premiere,   win_premiere,  '\ud83c\udfad Premiere',        '#e879f9'),
            (th_signed_box, win_signed,    '\ud83d\udce6 Signed Box',      '#c084fc'),
            (th_shoot,      win_shoot,     '\ud83c\udfac Shoot Spot',      '#a855f7'),
        ]
        n_tot = len(users_df)
        p_names, p_elig, p_pct, p_cols, p_seats = [], [], [], [], []
        for thr, seats, lbl, col in prize_rows:
            n_e = int((users_df['total_pts'] >= thr).sum())
            p_names.append(lbl)
            p_elig.append(n_e)
            p_pct.append(n_e / n_tot * 100)
            p_cols.append(col)
            p_seats.append(seats)

        fig3 = go.Figure()
        fig3.add_trace(go.Bar(
            x=p_elig, y=p_names, orientation='h',
            marker_color=p_cols, marker_line_width=0,
            name='Eligible Users',
            text=[f"{n:,}  ({p:.1f}%)" for n, p in zip(p_elig, p_pct)],
            textposition='auto', textfont=dict(size=10),
        ))
        # Seats-available tick markers
        fig3.add_trace(go.Scatter(
            x=p_seats, y=p_names, mode='markers',
            marker=dict(symbol='line-ew-open', size=14,
                        color='rgba(255,255,255,0.7)',
                        line=dict(width=2.5, color='rgba(255,255,255,0.7)')),
            name='Seats available',
        ))
        fig3.update_layout(
            **PLOT_LAYOUT, height=340,
            title='Eligible Users vs Seats Available',
            xaxis=dict(title='# Users', **axis_style()),
            yaxis=dict(autorange='reversed', **axis_style()),
        )
        fig3.update_layout(legend=dict(orientation='h', y=-0.18, font_size=10))
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Bars = eligible pool. │ white tick = seats. Huge gap → very competitive.")

    # Scenario comparison (if button clicked)
    if run_compare or 'scenario_results' in st.session_state:
        if run_compare:
            st.session_state['scenario_results'] = run_scenarios(**vars(cfg))
        sc_res = st.session_state['scenario_results']

        st.subheader("⚖️ Scenario Comparison")
        sc_cols = st.columns(3)
        colors  = {'Pessimistic': '#fb7185', 'Realistic': '#6381ff', 'Optimistic': '#10d9a0'}
        for i, (sc_name, sc_data) in enumerate(sc_res.items()):
            with sc_cols[i]:
                sc_n = sc_data['n_total']
                sc_k = sc_data['k_factor']
                sc_avg = sc_data['users_df']['total_pts'].mean()
                sc_fair= sc_data['fairness']['avg_fairness_score']
                st.markdown(
                    f"<div style='background:rgba(99,129,255,.06);border-radius:10px;"
                    f"padding:16px;border-top:3px solid {colors[sc_name]}'>"
                    f"<div style='font-size:.7rem;font-weight:700;text-transform:uppercase;"
                    f"color:{colors[sc_name]};margin-bottom:10px'>{sc_name}</div>"
                    f"<div style='font-size:1.6rem;font-weight:800'>{fmt_n(sc_n)}</div>"
                    f"<div style='font-size:.72rem;color:#8a96b0'>total users</div>"
                    f"<div style='margin-top:10px;font-size:.82rem'>K-factor: <b>{sc_k}</b></div>"
                    f"<div style='font-size:.82rem'>Avg pts: <b>{sc_avg:,.0f}</b></div>"
                    f"<div style='font-size:.82rem'>Fairness: <b>{sc_fair}/100</b></div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


# ════════════════════════════════════════════════════════════
# TAB 2 — VIRAL GROWTH
# ════════════════════════════════════════════════════════════
with t2:
    st.subheader("📈 Viral Growth — Referral Chain Analysis")

    col_kpis = st.columns(4)
    col_kpis[0].metric("🔗 K-Factor",         f"{kf:.3f}",
                       "= referrals per seed user",
                       delta_color="off" if kf < 1 else "normal")
    col_kpis[1].metric("👥 Referral Users",   fmt_n(N - seed_users))
    col_kpis[2].metric("📊 Referral Rate",     f"{(N-seed_users)/seed_users*100:.1f}%")
    col_kpis[3].metric("🌳 Max Gen Depth",
                        str(int(users_df['generation'].max())))

    if kf < 1:
        st.info(f"ℹ️ K-factor {kf} < 1 → referral growth is sub-viral (expected in {scenario} scenario). "
                f"Increase referral bonus or conversion rate to push K > 1 for exponential growth.")
    else:
        st.success(f"✅ K-factor {kf} > 1 → **viral loop active!** Growth is self-sustaining.")

    c1, c2 = st.columns([1.6, 1])

    with c1:
        # Daily user growth + new users per day
        fig = make_subplots(specs=[[{"secondary_y": True}]])
        fig.add_trace(go.Scatter(
            x=daily_df['day'], y=daily_df['cum_users'],
            name='Total Users', line=dict(color='#6381ff', width=2.5),
            fill='tozeroy', fillcolor='rgba(99,129,255,0.08)',
        ), secondary_y=False)
        fig.add_trace(go.Bar(
            x=daily_df['day'], y=daily_df['new_users'],
            name='New Referrals / Day', marker_color='rgba(16,217,160,.5)',
            marker_line_width=0,
        ), secondary_y=True)
        fig.update_layout(**PLOT_LAYOUT, height=300,
                          title="Daily User Growth & New Referrals")
        fig.update_xaxes(title_text="Day", **axis_style())
        fig.update_yaxes(title_text="Total Users", secondary_y=False, **axis_style())
        fig.update_yaxes(title_text="New Today", secondary_y=True, **axis_style())
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        # Referral generation breakdown
        if len(ref_gen) > 0:
            fig2 = go.Figure(go.Bar(
                x=[f"Gen {g}" for g in ref_gen['generation']],
                y=ref_gen['count'],
                marker_color=[PALETTE[i % len(PALETTE)] for i in range(len(ref_gen))],
                marker_line_width=0, text=ref_gen['count'].apply(fmt_n),
                textposition='outside',
            ))
            fig2.update_layout(**PLOT_LAYOUT, height=300,
                               title="Users by Referral Generation",
                               xaxis=dict(title="Generation", **axis_style()),
                               yaxis=dict(title="Users", **axis_style()),
                               showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

    # Avg points by generation
    fig3 = go.Figure()
    if len(ref_gen) > 0:
        fig3.add_trace(go.Bar(
            x=[f"Generation {g}" for g in ref_gen['generation']],
            y=ref_gen['avg_pts'],
            marker_color='#a78bfa', marker_line_width=0,
            name='Avg Points', text=ref_gen['avg_pts'].apply(lambda v: f"{v:,.0f}"),
            textposition='outside',
        ))
        fig3.add_trace(go.Scatter(
            x=[f"Generation {g}" for g in ref_gen['generation']],
            y=ref_gen['median_pts'],
            mode='lines+markers', name='Median Points',
            line=dict(color='#10d9a0', width=2), marker_size=7,
        ))
    fig3.update_layout(**PLOT_LAYOUT, height=260,
                       title="Average & Median Points by Referral Generation",
                       xaxis=dict(**axis_style()), yaxis=dict(title="Points", **axis_style()))
    st.plotly_chart(fig3, use_container_width=True)

    # Segment mix of referral users
    st.subheader("👥 Segment Breakdown — Seed vs. Referred Users")
    seed_segs = users_df[users_df['join_day'] == 0]['segment'].value_counts()
    ref_segs  = users_df[users_df['join_day'] > 0]['segment'].value_counts()

    fig4 = make_subplots(rows=1, cols=2, specs=[[{'type':'pie'}, {'type':'pie'}]],
                         subplot_titles=['Seed Users', 'Referred Users'])
    for i, (seg_data, title) in enumerate([(seed_segs, 'Seed'), (ref_segs, 'Referred')]):
        fig4.add_trace(go.Pie(
            labels=seg_data.index, values=seg_data.values,
            marker_colors=[rgba(SEG_COLORS[SEG_NAMES.index(n)], 0.8)
                           for n in seg_data.index],
            hole=0.55, textposition='outside', textfont_size=9,
        ), row=1, col=i+1)
    fig4.update_layout(**PLOT_LAYOUT, height=280, showlegend=True)
    st.plotly_chart(fig4, use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 3 — POINTS ENGINE
# ════════════════════════════════════════════════════════════
with t3:
    st.subheader("🎯 Points Engine — Where Are Points Coming From?")

    action_labels = ['Login', 'Streak Bonus', 'Push Notif',
                     'Trailer Watch', 'Teaser Watch',
                     'Share Content', 'Link Clicks', 'Referral']
    action_cols   = ['pts_login','pts_streak','pts_push',
                     'pts_trailer','pts_teaser',
                     'pts_share','pts_clicks','pts_ref']
    action_totals = [users_df[c].sum() for c in action_cols]
    action_avgs   = [users_df[c].mean() for c in action_cols]

    c1, c2 = st.columns(2)

    with c1:
        fig = go.Figure(go.Bar(
            x=action_totals,
            y=action_labels,
            orientation='h',
            marker=dict(color=PALETTE[:len(action_labels)],
                        line_width=0),
            text=[fmt_n(v) for v in action_totals],
            textposition='auto',
        ))
        fig.update_layout(**PLOT_LAYOUT, height=320,
                          title="Total Points by Action (All Users)",
                          xaxis=dict(title="Total Points", **axis_style()),
                          yaxis=dict(**axis_style()), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig2 = go.Figure(go.Bar(
            x=action_avgs,
            y=action_labels,
            orientation='h',
            marker=dict(color=[rgba(c, 0.67) for c in PALETTE[:len(action_labels)]],
                        line_width=0),
            text=[f"{v:,.0f}" for v in action_avgs],
            textposition='auto',
        ))
        fig2.update_layout(**PLOT_LAYOUT, height=320,
                           title="Avg Points per User by Action",
                           xaxis=dict(title="Avg Points", **axis_style()),
                           yaxis=dict(**axis_style()), showlegend=False)
        st.plotly_chart(fig2, use_container_width=True)

    # Points distribution by segment
    st.subheader("📦 Points Distribution by User Segment")
    fig3 = go.Figure()
    for i, seg in enumerate(SEG_NAMES):
        seg_data = users_df[users_df['segment'] == seg]['total_pts']
        if len(seg_data) > 0:
            fig3.add_trace(go.Box(
                y=seg_data, name=seg,
                marker_color=SEG_COLORS[i],
                line_color=SEG_COLORS[i],
                fillcolor=rgba(SEG_COLORS[i], 0.2),
                boxmean='sd',
            ))
    fig3.update_layout(**PLOT_LAYOUT, height=320,
                       yaxis=dict(title="Total Points", **axis_style()),
                       xaxis=dict(**axis_style()))
    st.plotly_chart(fig3, use_container_width=True)

    # Sharer persona breakdown
    c3, c4 = st.columns(2)
    with c3:
        st.subheader("📤 Sharer Persona Mix")
        persona_counts = users_df['persona'].value_counts()
        fig4 = go.Figure(go.Pie(
            labels=persona_counts.index, values=persona_counts.values,
            marker_colors=[rgba(PERSONA_COLORS[PERSONA_NAMES.index(p)], 0.8)
                           for p in persona_counts.index],
            hole=0.6, textfont_size=10,
        ))
        fig4.update_layout(**PLOT_LAYOUT, height=250, showlegend=True)
        st.plotly_chart(fig4, use_container_width=True)

    with c4:
        st.subheader("⚡ Avg Points: Persona vs. Segment")
        pivot = users_df.groupby(['segment','persona'])['total_pts'].mean().reset_index()
        pivot_wide = pivot.pivot(index='segment', columns='persona', values='total_pts').fillna(0)
        fig5 = go.Figure()
        for j, persona in enumerate(PERSONA_NAMES):
            if persona in pivot_wide.columns:
                fig5.add_trace(go.Bar(
                    name=persona,
                    x=pivot_wide.index,
                    y=pivot_wide[persona],
                    marker_color=PERSONA_COLORS[j],
                ))
        fig5.update_layout(**PLOT_LAYOUT, height=250,
                           barmode='group',
                           xaxis=dict(**axis_style()),
                           yaxis=dict(title="Avg Points", **axis_style()))
        st.plotly_chart(fig5, use_container_width=True)

    # Gamer impact
    if gamer_pct > 0:
        st.subheader("🎮 Gamer Impact Analysis")
        gamer_df   = users_df[users_df['is_gamer']]
        normal_df  = users_df[~users_df['is_gamer']]
        g1, g2, g3 = st.columns(3)
        g1.metric("👾 Gamer Users",        fmt_n(len(gamer_df)),
                  f"{len(gamer_df)/N*100:.1f}% of total")
        g2.metric("⚡ Avg Pts (Gamers)",   f"{gamer_df['total_pts'].mean():,.0f}")
        g3.metric("📊 Avg Pts (Normal)",   f"{normal_df['total_pts'].mean():,.0f}")

        share_of_click_pts = gamer_df['pts_clicks'].sum() / max(users_df['pts_clicks'].sum(), 1) * 100
        if share_of_click_pts > 30:
            st.warning(f"⚠️ Gamers hold **{share_of_click_pts:.0f}%** of all click-based points. "
                       f"Consider adding click rate-limiting to prevent abuse.")


# ════════════════════════════════════════════════════════════
# TAB 4 — PRIZE FUNNEL & FAIRNESS
# ════════════════════════════════════════════════════════════
with t4:
    st.subheader("🎟️ Prize Funnel — Eligibility & Fairness Analysis")

    # Eligibility funnel
    raffle_sorted = raffle_df.sort_values('threshold')
    fig = go.Figure(go.Funnel(
        y=raffle_sorted['prize'],
        x=raffle_sorted['n_eligible'],
        textinfo='value+percent initial',
        marker=dict(color=[rgba(TIER_COLORS[t], 0.8) for t in raffle_sorted['tier']]),
    ))
    fig.update_layout(**PLOT_LAYOUT, height=400,
                      title="Users Eligible per Prize (ordered by threshold)")
    st.plotly_chart(fig, use_container_width=True)

    # Fairness scorecard table
    st.subheader("📋 Fairness Scorecard — Every Prize")
    disp = raffle_df[['prize','threshold','n_winners','n_eligible',
                       'eligible_pct','total_tickets','gini',
                       'fairness_score','days_to_reach']].copy()
    disp.columns = ['Prize','Threshold (pts)','Winners','Eligible Users',
                    'Eligible %','Total Tickets','Gini','Fairness Score','Est. Days to Reach']
    disp['Fairness Score'] = disp['Fairness Score'].apply(fairness_badge)
    disp['Threshold (pts)'] = disp['Threshold (pts)'].apply(lambda v: f"{v:,}")
    disp['Eligible Users']  = disp['Eligible Users'].apply(lambda v: f"{v:,}")
    disp['Total Tickets']   = disp['Total Tickets'].apply(lambda v: f"{v:,}")
    st.dataframe(disp, use_container_width=True, hide_index=True)

    st.caption("**Gini**: 0 = perfectly equal tickets, 1 = one user holds all tickets. "
               "**Fairness Score**: composite of eligibility % + ticket equality. "
               "🟢 >75 = excellent, 🟡 50-75 = moderate, 🔴 <50 = too skewed.")

    # Lorenz curves
    st.subheader("📐 Raffle Ticket Lorenz Curves — Inequality Visualised")
    st.caption("The further a curve bows below the diagonal, the more skewed ticket ownership is.")

    sel_prizes = st.multiselect(
        "Select prizes to compare",
        options=raffle_df['prize'].tolist(),
        default=raffle_df['prize'].tolist()[:4],
    )

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], mode='lines',
        line=dict(color='rgba(255,255,255,0.2)', dash='dash', width=1),
        name='Perfect Equality',
    ))
    for i, prize_row in raffle_df[raffle_df['prize'].isin(sel_prizes)].iterrows():
        pid = prize_row['prize_id']
        thresh = prize_row['threshold']
        elig_pts = users_df[users_df['total_pts'] >= thresh]['total_pts'].values
        if len(elig_pts) > 0:
            tickets  = np.floor(elig_pts / thresh)
            x_lor, y_lor = lorenz_curve(tickets)
            fig2.add_trace(go.Scatter(
                x=x_lor, y=y_lor, mode='lines',
                name=prize_row['prize'],
                line=dict(width=2),
            ))
    fig2.update_layout(**PLOT_LAYOUT, height=360,
                       xaxis=dict(title="Cumulative % of Users", range=[0, 1], **axis_style()),
                       yaxis=dict(title="Cumulative % of Tickets", range=[0, 1], **axis_style()))
    st.plotly_chart(fig2, use_container_width=True)

    # Stake & Win simulation analysis
    st.subheader("♻️ Stake & Win — Retention Effect Analysis")
    st.markdown("""
    <div class='insight-box'>
    <b>How Stake & Win works here:</b><br>
    When a user wins a raffle, only the <b>threshold amount</b> is deducted. Losers keep all their points.
    This means users stay motivated to keep earning after each draw — no "reset from zero" penalty.
    </div>
    """, unsafe_allow_html=True)

    sw_cols = st.columns(len(raffle_df))
    for i, row in raffle_df.iterrows():
        thresh = row['threshold']
        n_win  = row['n_actual_winners']
        n_elig = row['n_eligible']
        n_lose = n_elig - n_win
        with sw_cols[i % len(sw_cols)]:
            st.markdown(
                f"<div style='background:rgba(99,129,255,.06);border-radius:8px;"
                f"padding:10px;text-align:center;margin-bottom:8px'>"
                f"<div style='font-size:.68rem;color:#8a96b0'>{row['prize']}</div>"
                f"<div style='color:#10d9a0;font-weight:700'>{n_win:,} win</div>"
                f"<div style='color:#6381ff;font-size:.75rem'>{n_lose:,} keep pts</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # Sensitivity: what if we lower the shooting spot threshold?
    st.subheader("🔧 Threshold Sensitivity — Shooting Spot Visit")
    test_thresholds = range(2000, 12001, 1000)
    elig_counts = []
    for t in test_thresholds:
        elig_counts.append((users_df['total_pts'] >= t).sum())

    fig3 = go.Figure()
    fig3.add_trace(go.Scatter(
        x=list(test_thresholds), y=elig_counts,
        mode='lines+markers', line=dict(color='#c084fc', width=2.5),
        marker=dict(size=7, color='#c084fc'),
        fill='tozeroy', fillcolor='rgba(192,132,252,0.08)',
    ))
    fig3.add_vline(x=th_shoot, line_dash='dash', line_color='#f59e0b',
                   annotation_text=f"Current: {th_shoot:,} pts",
                   annotation_font_color='#f59e0b')
    fig3.update_layout(**PLOT_LAYOUT, height=260,
                       title="Eligible Users for Shooting Spot vs. Threshold",
                       xaxis=dict(title="Point Threshold", tickformat=',d', **axis_style()),
                       yaxis=dict(title="Eligible Users", **axis_style()))
    st.plotly_chart(fig3, use_container_width=True)


# ════════════════════════════════════════════════════════════
# TAB 5 — LEADERBOARD
# ════════════════════════════════════════════════════════════
with t5:
    st.subheader("🏆 Leaderboard Analysis")

    lb_tab1, lb_tab2, lb_tab3, lb_tab4 = st.tabs(
        ["Weekly", "Monthly", "All-Time Top 10", "New User Fairness"]
    )

    seg_color_map = dict(zip(SEG_NAMES, SEG_COLORS))

    with lb_tab1:
        if weekly_lb:
            week_sel = st.slider("Select Week", 1, len(weekly_lb), len(weekly_lb))
            wk       = weekly_lb[week_sel - 1]
            wk_df    = pd.DataFrame({
                'Rank':      range(1, 21),
                'User ID':   [f"#{u}" for u in wk['user_ids']],
                'Segment':   wk['segments'],
                'Gen':       [f"G{g}" for g in wk['gens']],
                'Joined Day': wk['join_days'],
                'Week Points': [f"{p:,.0f}" for p in wk['points']],
            })
            st.dataframe(wk_df, use_container_width=True, hide_index=True)
            seg_counts = pd.Series(wk['segments']).value_counts()
            fig = go.Figure(go.Bar(
                x=seg_counts.index, y=seg_counts.values,
                marker_color=[seg_color_map.get(s,'#6381ff') for s in seg_counts.index],
                marker_line_width=0,
            ))
            fig.update_layout(**PLOT_LAYOUT, height=220,
                              title=f"Week {week_sel} Top-20 Segment Breakdown",
                              xaxis=dict(**axis_style()), yaxis=dict(**axis_style()),
                              showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    with lb_tab2:
        if monthly_lb:
            mo_sel = st.radio("Select Month", [f"Month {m['month']}" for m in monthly_lb],
                              horizontal=True)
            mo_idx = int(mo_sel.split()[-1]) - 1
            mo     = monthly_lb[mo_idx]
            mo_df  = pd.DataFrame({
                'Rank':       range(1, 21),
                'User ID':    [f"#{u}" for u in mo['user_ids']],
                'Segment':    mo['segments'],
                'Gen':        [f"G{g}" for g in mo['gens']],
                'Joined Day': mo['join_days'],
                'Month Points':[f"{p:,.0f}" for p in mo['points']],
            })
            st.dataframe(mo_df, use_container_width=True, hide_index=True)

    with lb_tab3:
        at = alltime_lb
        at_df = pd.DataFrame({
            'Rank':       range(1, 11),
            'User ID':    [f"#{u}" for u in at['user_ids']],
            'Segment':    at['segments'],
            'Gen':        [f"G{g}" for g in at['gens']],
            'Joined Day': at['join_days'],
            'All-Time Points': [f"{p:,.0f}" for p in at['points']],
        })
        st.dataframe(at_df, use_container_width=True, hide_index=True)

        fig = go.Figure(go.Bar(
            x=[f"#{u}" for u in at['user_ids']],
            y=at['points'],
            marker_color=PALETTE[:10],
            marker_line_width=0,
            text=[f"{p:,.0f}" for p in at['points']],
            textposition='outside',
        ))
        fig.update_layout(**PLOT_LAYOUT, height=300,
                          title="All-Time Top 10 Points",
                          xaxis=dict(**axis_style()), yaxis=dict(title="Points", **axis_style()),
                          showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    with lb_tab4:
        st.markdown("""
        <div class='insight-box'>
        <b>New User Fairness:</b> With weekly/monthly resets, a user who joins mid-campaign can still
        compete on an equal footing. This chart shows what join-day users appear on weekly leaderboards.
        </div>
        """, unsafe_allow_html=True)

        f1, f2, f3 = st.columns(3)
        f1.metric("🆕 New Users in Weekly Top-20",
                  f"{fairness['new_user_lb_pct']:.1f}%",
                  "joined within 1 week of that leaderboard")
        f2.metric("📊 Overall Gini (Points)",
                  f"{fairness['gini_overall']:.3f}",
                  "0=equal, 1=one person has all")
        f3.metric("✅ Users with Any Prize Eligibility",
                  f"{fairness['pct_any_eligible']:.1f}%")

        # Join day distribution of leaderboard appearances
        all_join_days = []
        for wk in weekly_lb:
            all_join_days.extend(wk['join_days'])

        if all_join_days:
            fig = go.Figure(go.Histogram(
                x=all_join_days, nbinsx=30,
                marker_color='#6381ff', opacity=0.75,
                marker_line_color='rgba(99,129,255,.3)', marker_line_width=0.5,
            ))
            fig.update_layout(**PLOT_LAYOUT, height=280,
                              title="Join Day of Weekly Leaderboard Appearances",
                              xaxis=dict(title="User Join Day (0=Day 1)", **axis_style()),
                              yaxis=dict(title="Appearances", **axis_style()))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("A flat distribution = users from all join dates appear equally on leaderboards ✅")


# ════════════════════════════════════════════════════════════
# TAB 6 — BUDGET & ROI
# ════════════════════════════════════════════════════════════
with t6:
    st.subheader("💰 Prize Budget & ROI Analysis")

    st.markdown(
        "<div class='insight-box'>Enter estimated monetary values below to compute "
        "total prize budget and compare it against your acquisition cost.</div>",
        unsafe_allow_html=True,
    )

    b1, b2 = st.columns(2)
    with b1:
        cost_per_paid_install = st.number_input("Cost per Paid Install (₹)", 0, 500, 30, 5)
    with b2:
        prize_value_multiplier = st.slider("Prize Tier Value Multiplier", 0.5, 3.0, 1.0, 0.1)

    # Prize cost estimates
    default_values = {
        '🎬 Shooting Spot Visit':        50_000,
        '🎤 Audio Launch':               2_000,
        '🤝 Meet & Greet with Actors':   3_000,
        '🎭 Exclusive Premiere Show':    5_000,
        '🎬 Private Screening':          1_500,
        '🥂 Success Party':              2_000,
        '🎙️ Ask the Crew':               500,
        '👕 T-Shirt (Round 1 · Day 30)': 500,
        '🧥 Hoodie (Round 2 · Day 60)':  1_500,
        '📦 Signed Merch Box (R3 · Day 90)': 3_000,
    }

    budget_rows = []
    for _, row in raffle_df.iterrows():
        base_val = default_values.get(row['prize'], 1000)
        unit_val = int(base_val * prize_value_multiplier)
        n_win    = row['n_actual_winners']
        total    = unit_val * n_win
        budget_rows.append({
            'Prize':          row['prize'],
            'Tier':           row['tier'].title(),
            'Winners':        n_win,
            'Value / Winner (₹)': f"₹{unit_val:,}",
            'Total Cost (₹)':     total,
        })

    budget_df = pd.DataFrame(budget_rows)
    total_prize_budget = budget_df['Total Cost (₹)'].sum()
    paid_acquisition   = seed_users * cost_per_paid_install
    referral_users     = N - seed_users
    total_investment   = paid_acquisition + total_prize_budget
    cost_per_user      = total_investment / N if N > 0 else 0

    # KPIs
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("🏆 Total Prize Budget",  f"₹{total_prize_budget:,.0f}")
    r2.metric("💸 Paid Acquisition",    f"₹{paid_acquisition:,.0f}",
              f"{seed_users:,} users × ₹{cost_per_paid_install}")
    r3.metric("💡 Total Investment",    f"₹{total_investment:,.0f}")
    r4.metric("📊 Effective Cost/User", f"₹{cost_per_user:,.0f}",
              f"vs ₹{cost_per_paid_install} paid-only")

    # Budget breakdown chart
    disp_budget = budget_df.copy()
    disp_budget['Total Cost (₹)'] = disp_budget['Total Cost (₹)'].apply(lambda v: f"₹{v:,}")
    st.dataframe(disp_budget, use_container_width=True, hide_index=True)

    fig = go.Figure(go.Bar(
        x=[r['Prize'] for r in budget_rows],
        y=[r['Total Cost (₹)'] for r in budget_rows],
        marker_color=[rgba(TIER_COLORS[raffle_df.iloc[i]['tier']], 0.8)
                      for i in range(len(budget_rows))],
        marker_line_width=0,
        text=[f"₹{r['Total Cost (₹)']:,}" for r in budget_rows],
        textposition='outside',
    ))
    fig.update_layout(**PLOT_LAYOUT, height=320,
                      title="Prize Budget by Prize (₹)",
                      xaxis=dict(tickangle=-30, **axis_style()),
                      yaxis=dict(title="Total Cost (₹)", **axis_style()),
                      showlegend=False)
    st.plotly_chart(fig, use_container_width=True)

    # Investment waterfall
    waterfall_data = [
        ("Paid Acquisition", paid_acquisition, '#6381ff'),
        ("Prize Budget",     total_prize_budget, '#f59e0b'),
        ("Total",            total_investment,   '#10d9a0'),
    ]
    fig2 = go.Figure(go.Waterfall(
        name="Investment", orientation="v",
        measure=["relative", "relative", "total"],
        x=[w[0] for w in waterfall_data],
        y=[w[1] for w in waterfall_data],
        connector=dict(line=dict(color='rgba(99,129,255,.4)')),
        increasing=dict(marker_color='#6381ff'),
        totals=dict(marker_color='#10d9a0'),
        text=[f"₹{w[1]:,.0f}" for w in waterfall_data],
        textposition='outside',
    ))
    fig2.update_layout(**PLOT_LAYOUT, height=300,
                       title="Investment Breakdown",
                       yaxis=dict(title="₹", **axis_style()),
                       xaxis=dict(**axis_style()))
    st.plotly_chart(fig2, use_container_width=True)

    # Referral savings
    savings = referral_users * cost_per_paid_install
    st.success(
        f"💡 **Referral ROI:** {referral_users:,} users acquired through referrals saved you "
        f"**₹{savings:,.0f}** compared to paid acquisition at ₹{cost_per_paid_install}/install."
    )


# ── DB save handler ───────────────────────────────────────────
if save_to_db:
    with st.spinner("💾 Saving simulation to SQLite…"):
        label = f"{scenario} · {seed_users:,} users · day {pd.Timestamp.now().strftime('%H:%M')}"
        run_id = db_layer.save_run(res, label=label)
        st.session_state['last_run_id'] = run_id
    st.sidebar.success(f"✅ Saved as run_id **{run_id}**")


# ════════════════════════════════════════════════════════════
# TAB 7 — USER JOURNEY
# ════════════════════════════════════════════════════════════
with t7:
    st.subheader("🔍 User Journey — Story Mode")
    st.caption(
        "Enter any User ID to see their full journey: every login, share, "
        "referral, streak bonus, and tier upgrade — day by day, as it happened."
    )

    # ── User ID selector ──────────────────────────────────────
    jc1, jc2, jc3 = st.columns([1, 1, 2])
    with jc1:
        story_uid = st.number_input(
            "Enter User ID", min_value=0, max_value=N - 1,
            value=0, step=1,
        )
    with jc2:
        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)
        random_uid = st.button("🎲 Random User")
    if random_uid:
        import random
        story_uid = random.randint(0, N - 1)

    with jc3:
        u = users_df.iloc[int(story_uid)]
        seg_ev   = int((users_df['user_id'] == story_uid).sum())
        seg_days = int((events_df['user_id'] == story_uid).shape[0])
        st.markdown(
            f"<div style='background:rgba(99,129,255,.07);border-radius:8px;"
            f"padding:8px 14px;font-size:.8rem;color:#8a96b0;margin-top:4px'>"
            f"<b style='color:#e8edf5'>User #{int(story_uid)}</b> &nbsp;·&nbsp; "
            f"{u['segment']} &nbsp;·&nbsp; {u['persona']} &nbsp;·&nbsp; "
            f"Joined Day {u['join_day']} &nbsp;·&nbsp; "
            f"{seg_days} active days &nbsp;·&nbsp; "
            f"<b style='color:#6381ff'>{u['total_pts']:,.0f} pts</b></div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Personalised story ────────────────────────────────────
    journey_story.render_user_story(
        user_id=int(story_uid),
        users_df=users_df,
        events_df=events_df,
        referrer_series=referrer_series,
        PLOT_LAYOUT=PLOT_LAYOUT,
        axis_style=axis_style,
    )

    st.divider()

    # ── DB requirement check ──────────────────────────────────
    import os
    db_exists = os.path.exists(db_layer.DEFAULT_DB)
    run_list  = db_layer.list_runs() if db_exists else pd.DataFrame()

    if not db_exists or len(run_list) == 0:
        st.info(
            "👈 No saved runs yet. Click **💾 Save Run to SQLite DB** in the sidebar first, "
            "then come back here to explore individual user journeys."
        )
    else:
        # Run selector
        run_options = {
            f"Run #{r['run_id']} — {r['label']} ({r['total_users']:,} users)": r['run_id']
            for _, r in run_list.iterrows()
        }
        sel_run_label = st.selectbox("Select Saved Run", list(run_options.keys()))
        sel_run_id    = run_options[sel_run_label]

        # User search
        st.divider()
        sc1, sc2, sc3 = st.columns([1.2, 1, 1])
        with sc1:
            uid_input = st.text_input("Search by User ID (e.g. 42 or #42)", value="")
        with sc2:
            seg_filter = st.selectbox("Filter by Segment", ["All"] + SEG_NAMES)
        with sc3:
            min_pts_filter = st.number_input("Min Total Points", 0, 100_000, 0, 500)

        search_df = db_layer.search_users(
            run_id=sel_run_id,
            query=uid_input.strip(),
            segment=seg_filter,
            min_pts=min_pts_filter,
        )

        if len(search_df) == 0:
            st.warning("No users match your filters.")
        else:
            st.caption(f"Showing top {len(search_df)} users by points")
            # Clickable table
            search_df['referrer_id'] = search_df['referrer_id'].apply(
                lambda v: f"#{int(v)}" if pd.notna(v) else "— (seed)"
            )
            st.dataframe(
                search_df.rename(columns={
                    'user_id': 'User ID', 'segment': 'Segment',
                    'persona': 'Persona', 'join_day': 'Join Day',
                    'generation': 'Gen', 'referrer_id': 'Referred By',
                    'total_pts': 'Total Points',
                }),
                use_container_width=True, hide_index=True,
            )

            st.divider()
            sel_uid = st.number_input(
                "Enter User ID for full journey", 0, N - 1,
                value=int(search_df['user_id'].iloc[0]),
            )

            # ── Load user data ────────────────────────────────
            profile = db_layer.get_user_profile(sel_uid, sel_run_id)
            journey = db_layer.get_user_daily_journey(sel_uid, sel_run_id)
            raffles = db_layer.get_user_raffles(sel_uid, sel_run_id)
            lb_hist = db_layer.get_user_leaderboard_history(sel_uid, sel_run_id)
            my_refs = db_layer.get_user_referrals(sel_uid, sel_run_id)
            ref_by  = db_layer.get_referrer_of(sel_uid, sel_run_id)

            if not profile:
                st.error(f"User #{sel_uid} not found in this run.")
            else:
                # ── Profile card ──────────────────────────────
                seg_col = SEG_COLORS[SEG_NAMES.index(profile['segment'])] \
                          if profile['segment'] in SEG_NAMES else '#6381ff'
                ref_txt = f"Referred by #{int(ref_by['referrer_id'])}" \
                          if ref_by else "Seed User (original install)"

                st.markdown(
                    f"<div style='background:rgba(99,129,255,.07);border-radius:12px;"
                    f"padding:18px 24px;border-left:4px solid {seg_col};margin-bottom:12px'>"
                    f"<div style='font-size:1.3rem;font-weight:800;color:#e8edf5'>"
                    f"User #{sel_uid} &nbsp;"
                    f"<span style='font-size:.85rem;background:{seg_col}33;color:{seg_col};"
                    f"border-radius:20px;padding:3px 10px'>{profile['segment']}</span>"
                    f"{'&nbsp;<span style=\"font-size:.75rem;background:rgba(251,113,133,.15);'
                      'color:#fb7185;border-radius:20px;padding:3px 10px\">🎮 Gamer</span>' if profile['is_gamer'] else ''}"
                    f"</div>"
                    f"<div style='margin-top:8px;font-size:.85rem;color:#8a96b0'>"
                    f"📅 Joined Day <b>{profile['join_day']}</b> &nbsp;·&nbsp; "
                    f"Generation <b>G{profile['generation']}</b> &nbsp;·&nbsp; "
                    f"Persona: <b>{profile['persona']}</b> &nbsp;·&nbsp; {ref_txt}"
                    f"</div>"
                    f"<div style='margin-top:10px;font-size:1.1rem;font-weight:700;color:#6381ff'>"
                    f"⚡ {profile['total_pts']:,.0f} total points</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )

                # ── Point breakdown pills ─────────────────────
                pc1, pc2, pc3, pc4, pc5, pc6, pc7, pc8 = st.columns(8)
                pill_data = [
                    (pc1, "Login",    profile['pts_login'],   '#6381ff'),
                    (pc2, "Streak",   profile['pts_streak'],  '#a78bfa'),
                    (pc3, "Push",     profile['pts_push'],    '#38bdf8'),
                    (pc4, "Trailer",  profile['pts_trailer'], '#10d9a0'),
                    (pc5, "Teaser",   profile['pts_teaser'],  '#34d399'),
                    (pc6, "Share",    profile['pts_share'],   '#f59e0b'),
                    (pc7, "Clicks",   profile['pts_clicks'],  '#f472b6'),
                    (pc8, "Referral", profile['pts_ref'],     '#fb7185'),
                ]
                for col, label, val, col_hex in pill_data:
                    col.markdown(
                        f"<div style='text-align:center;background:rgba(99,129,255,.06);"
                        f"border-radius:8px;padding:8px 4px'>"
                        f"<div style='font-size:.68rem;color:#8a96b0'>{label}</div>"
                        f"<div style='font-weight:700;color:{col_hex};font-size:.95rem'>"
                        f"{val:,.0f}</div></div>",
                        unsafe_allow_html=True,
                    )

                st.divider()

                # ── Daily point timeline ──────────────────────
                if len(journey) > 0:
                    st.subheader("📅 Day-by-Day Point Timeline")

                    action_cols_j = ['pts_login', 'pts_streak', 'pts_push',
                                     'pts_trailer', 'pts_teaser', 'pts_share',
                                     'pts_clicks', 'pts_ref']
                    action_names  = ['Login', 'Streak', 'Push', 'Trailer',
                                     'Teaser', 'Share', 'Clicks', 'Referral']
                    action_colors = ['#6381ff', '#a78bfa', '#38bdf8', '#10d9a0',
                                     '#34d399', '#f59e0b', '#f472b6', '#fb7185']

                    fig = go.Figure()
                    for ac, an, acol in zip(action_cols_j, action_names, action_colors):
                        mask = journey[ac] > 0
                        if mask.any():
                            fig.add_trace(go.Bar(
                                x=journey.loc[mask, 'day'],
                                y=journey.loc[mask, ac],
                                name=an, marker_color=acol,
                                marker_line_width=0,
                            ))
                    fig.add_trace(go.Scatter(
                        x=journey['day'], y=journey['cum_pts'],
                        name='Cumulative', mode='lines',
                        line=dict(color='#ffffff', width=2, dash='dot'),
                        yaxis='y2',
                    ))
                    fig.update_layout(
                        **PLOT_LAYOUT, height=340, barmode='stack',
                        title=f"User #{sel_uid} — Daily Points (stacked) + Cumulative",
                        xaxis=dict(title="Day", **axis_style()),
                        yaxis=dict(title="Points Earned Today", **axis_style()),
                        yaxis2=dict(title="Cumulative Points", overlaying='y', side='right',
                                    **axis_style()),
                    )
                    st.plotly_chart(fig, use_container_width=True)

                    # Login streak visualisation
                    st.subheader("🔥 Login Streak History")
                    fig_s = go.Figure()
                    fig_s.add_trace(go.Scatter(
                        x=journey['day'], y=journey['streak_count'],
                        mode='lines+markers', fill='tozeroy',
                        fillcolor='rgba(99,129,255,0.1)',
                        line=dict(color='#6381ff', width=2),
                        marker=dict(size=5, color=journey['streak_count'],
                                    colorscale='Blues', showscale=False),
                        name='Streak',
                    ))
                    # Mark streak bonus days
                    for milestone, label, color in [(7, '7d', '#10d9a0'),
                                                    (15, '15d', '#f59e0b'),
                                                    (30, '30d', '#c084fc')]:
                        bonus_days = journey[journey['streak_count'] == milestone]['day']
                        if len(bonus_days):
                            fig_s.add_trace(go.Scatter(
                                x=bonus_days,
                                y=[milestone] * len(bonus_days),
                                mode='markers', name=f'{label} bonus',
                                marker=dict(symbol='star', size=14, color=color),
                            ))
                    fig_s.update_layout(
                        **PLOT_LAYOUT, height=240,
                        xaxis=dict(title="Day", **axis_style()),
                        yaxis=dict(title="Streak Days", **axis_style()),
                    )
                    st.plotly_chart(fig_s, use_container_width=True)
                else:
                    st.info("No active days recorded for this user.")

                st.divider()
                j1, j2 = st.columns(2)

                # ── Raffle history ────────────────────────────
                with j1:
                    st.subheader("🎟️ Raffle History")
                    if len(raffles) > 0:
                        for _, r in raffles.iterrows():
                            won_txt  = "🏆 WON" if r['won'] else "🎲 Entered"
                            won_col  = "#10d9a0" if r['won'] else "#8a96b0"
                            tier_col = TIER_COLORS.get(r['tier'], '#6381ff')
                            st.markdown(
                                f"<div style='background:rgba(99,129,255,.06);"
                                f"border-radius:8px;padding:10px 14px;margin:4px 0;"
                                f"border-left:3px solid {tier_col}'>"
                                f"<div style='font-size:.82rem'>{r['prize_label']}</div>"
                                f"<div style='font-size:.75rem;color:#8a96b0'>"
                                f"Threshold: {r['threshold']:,} pts &nbsp;·&nbsp; "
                                f"Tickets: {r['tickets']} &nbsp;·&nbsp; "
                                f"<span style='color:{won_col};font-weight:700'>{won_txt}</span>"
                                f"</div></div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("Not eligible for any raffle in this run.")

                # ── Leaderboard appearances ───────────────────
                with j2:
                    st.subheader("🏆 Leaderboard Appearances")
                    if len(lb_hist) > 0:
                        for _, l in lb_hist.iterrows():
                            type_icon = {"weekly": "📆", "monthly": "📅",
                                         "alltime": "🌟"}.get(l['lb_type'], "📊")
                            st.markdown(
                                f"<div style='background:rgba(99,129,255,.06);"
                                f"border-radius:8px;padding:10px 14px;margin:4px 0'>"
                                f"<div style='font-size:.82rem'>"
                                f"{type_icon} {l['lb_type'].title()} — "
                                f"Period {l['period']} (Day {l['day_end']})</div>"
                                f"<div style='font-size:.75rem;color:#8a96b0'>"
                                f"Rank <b style='color:#f59e0b'>#{l['rank_pos']}</b> &nbsp;·&nbsp; "
                                f"{l['points']:,.0f} pts</div></div>",
                                unsafe_allow_html=True,
                            )
                    else:
                        st.info("This user never appeared in the top-20.")

                # ── Referral tree ─────────────────────────────
                st.divider()
                st.subheader("🌳 Referral Tree")
                if len(my_refs) > 0:
                    st.caption(
                        f"User #{sel_uid} directly referred **{len(my_refs)}** people. "
                        f"Combined pts earned by referrals: **{my_refs['total_pts'].sum():,.0f}**"
                    )
                    my_refs['user_id']   = my_refs['referee_id'].apply(lambda v: f"#{int(v)}")
                    my_refs['join_day']  = my_refs['join_day'].astype(int)
                    my_refs['total_pts'] = my_refs['total_pts'].apply(lambda v: f"{v:,.0f}")
                    st.dataframe(
                        my_refs[['user_id', 'segment', 'join_day', 'total_pts']].rename(
                            columns={'user_id': 'Referred User', 'segment': 'Segment',
                                     'join_day': 'Joined Day', 'total_pts': 'Total Points'}
                        ),
                        use_container_width=True, hide_index=True,
                    )
                elif profile['join_day'] == 0 or ref_by:
                    st.info("This user has not referred anyone yet.")
                else:
                    st.info("No referral data.")
