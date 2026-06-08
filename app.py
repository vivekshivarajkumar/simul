"""
app.py  —  EngageIQ
Movie Campaign Intelligence Platform · Streamlit Dashboard
"""


import json

import streamlit as st
import pandas as pd

from simulation import (
    SimConfig, simulate, simulate_all_scenarios,
    SEG_NAMES, SEG_COLORS, PERSONA_NAMES, PERSONA_COLORS,
    TIER_COLORS,
)
import db as db_layer

from ui_helpers import (
    PALETTE, PLOT_LAYOUT, DARK_CSS,
    axis_style, rgba, fmt_n, fairness_badge,
)
from sidebar import render_sidebar
from tabs.tab1_overview   import render_tab1
from tabs.tab2_viral      import render_tab2
from tabs.tab3_points     import render_tab3
from tabs.tab4_prizes     import render_tab4
from tabs.tab5_leaderboard import render_tab5
from tabs.tab6_budget     import render_tab6
from tabs.tab7_journey    import render_tab7

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="EngageIQ — Movie Campaign Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Premium dark theme ────────────────────────────────────────
st.markdown(DARK_CSS, unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────
sb = render_sidebar()

# Unpack sidebar values
seed_users        = sb['seed_users']
campaign_days     = sb['campaign_days']
active_campaign_ids = sb['active_campaign_ids']
scenario          = sb['scenario']
rand_seed         = sb['rand_seed']
custom_sp         = sb['custom_sp']
pts_push          = sb['pts_push']
pts_login         = sb['pts_login']
pts_trailer       = sb['pts_trailer']
pts_teaser        = sb['pts_teaser']
pts_promo         = sb['pts_promo']
pts_share         = sb['pts_share']
pts_ugc           = sb['pts_ugc']
trailer_completion_rate = sb['trailer_completion_rate']
teaser_completion_rate  = sb['teaser_completion_rate']
promo_completion_rate   = sb['promo_completion_rate']
invite_task_completion_rate = sb['invite_task_completion_rate']
ugc_completion_rate = sb['ugc_completion_rate']
ugc_verification_rate = sb['ugc_verification_rate']
pts_referral      = sb['pts_referral']
pts_s7            = sb['pts_s7']
pts_s15           = sb['pts_s15']
pts_s30           = sb['pts_s30']
pts_click_tr      = sb['pts_click_tr']
pts_click_ts      = sb['pts_click_ts']
pts_click_po      = sb['pts_click_po']
pts_click_pr      = sb['pts_click_pr']
ref_conv          = sb['ref_conv']
invite_task_required = sb['invite_task_required']
pts_invite_task   = sb['pts_invite_task']
th_ask_crew       = sb['th_ask_crew']
th_tshirt         = sb['th_tshirt']
th_screening      = sb['th_screening']
th_success        = sb['th_success']
th_meet           = sb['th_meet']
th_audio          = sb['th_audio']
th_hoodie         = sb['th_hoodie']
th_premiere       = sb['th_premiere']
th_signed_box     = sb['th_signed_box']
th_shoot          = sb['th_shoot']
win_ask_crew      = sb['win_ask_crew']
win_tshirt        = sb['win_tshirt']
win_screening     = sb['win_screening']
win_success       = sb['win_success']
win_meet          = sb['win_meet']
win_audio         = sb['win_audio']
win_hoodie        = sb['win_hoodie']
win_premiere      = sb['win_premiere']
win_signed        = sb['win_signed']
win_shoot         = sb['win_shoot']
gamer_pct         = sb['gamer_pct']
gamer_mult        = sb['gamer_mult']
tier_silver_cost  = sb['tier_silver_cost']
tier_gold_cost    = sb['tier_gold_cost']
tier_platinum_cost = sb['tier_platinum_cost']
tier_upgrade_rate = sb['tier_upgrade_rate']
quiz_per_day      = sb['quiz_per_day']
quiz_part_rate    = sb['quiz_part_rate']
quiz_q_pts        = sb['quiz_q_pts']
engagement_decay_enabled = sb['engagement_decay_enabled']
# ── Build config ──────────────────────────────────────────────
cfg = SimConfig(
    seed_users=seed_users, campaign_days=campaign_days,
    random_seed=rand_seed, scenario=scenario,
    active_campaign_ids=active_campaign_ids,
    pts_push_notif=pts_push, pts_daily_login=pts_login,
    pts_watch_trailer=pts_trailer, pts_watch_teaser=pts_teaser,
    pts_watch_promo=pts_promo,
    pts_share_content=pts_share, pts_ugc_social=pts_ugc,
    pts_referral_each=pts_referral,
    trailer_completion_rate=trailer_completion_rate,
    teaser_completion_rate=teaser_completion_rate,
    promo_completion_rate=promo_completion_rate,
    invite_task_completion_rate=invite_task_completion_rate,
    ugc_completion_rate=ugc_completion_rate,
    ugc_verification_rate=ugc_verification_rate,
    pts_streak_7=pts_s7, pts_streak_15=pts_s15, pts_streak_30=pts_s30,
    pts_click_trailer=pts_click_tr, pts_click_teaser=pts_click_ts,
    pts_click_poster=pts_click_po, pts_click_promo=pts_click_pr,
    referral_conv_rate=ref_conv,
    invite_task_required_friends=invite_task_required,
    pts_invite_task=pts_invite_task,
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
    quiz_per_day=quiz_per_day,
    quiz_participation_rate=quiz_part_rate,
    quiz_question_pts=quiz_q_pts,
    engagement_decay_enabled=engagement_decay_enabled,
    scenario_params_override=custom_sp,
)


# ── Cached simulation ─────────────────────────────────────────
@st.cache_data(show_spinner="🧠 EngageIQ is running the simulation…")
def run_cached(**kwargs):
    c = SimConfig(**kwargs)
    return simulate(c)


@st.cache_data(show_spinner="📊 Comparing all 3 scenarios…")
def run_scenarios(**kwargs):
    c = SimConfig(**kwargs)
    return simulate_all_scenarios(c)


_run_fp = json.dumps(vars(cfg), sort_keys=True, default=str)
_has_prior_run = 'simulation_result' in st.session_state
settings_changed = _has_prior_run and st.session_state.get('_active_run_fingerprint') != _run_fp

run_requested = False
rerun_notice = st.empty()
if settings_changed:
    with rerun_notice.container():
        notice_col, button_col = st.columns([3, 1])
        with notice_col:
            st.warning("Settings changed. Rerun to apply.", icon="⚠️")
        with button_col:
            run_requested = st.button(
                "Run / Rerun",
                type="primary",
                use_container_width=True,
            )

if run_requested or not _has_prior_run:
    res = run_cached(**vars(cfg))

    st.session_state['simulation_result'] = res
    st.session_state.pop('scenario_results', None)
    st.session_state.pop('scenario_results_fingerprint', None)
    st.session_state['active_cfg'] = cfg
    st.session_state['_active_run_fingerprint'] = _run_fp
    st.session_state.pop('last_run_id', None)
    st.session_state.pop('last_saved_fingerprint', None)
    settings_changed = False
    rerun_notice.empty()
else:
    res = st.session_state['simulation_result']

active_cfg = st.session_state.get('active_cfg', cfg)
active_run_fp = st.session_state.get('_active_run_fingerprint')
scenario_results = (
    st.session_state.get('scenario_results', {})
    if st.session_state.get('scenario_results_fingerprint') == active_run_fp
    else {}
)

N  = res['n_total']
kf = res['k_factor']
display_seed_users = res['config'].seed_users
display_campaign_days = res['config'].campaign_days
selected_campaign_count = len(active_cfg.active_campaign_ids)

# ── Turso save control ────────────────────────────────────────
with st.sidebar:
    st.divider()
    st.subheader("💾 Turso")
    save_disabled = st.session_state.get('last_saved_fingerprint') == active_run_fp
    save_current_run = st.button(
        "Save Current Run to Turso",
        type="secondary",
        use_container_width=True,
        disabled=save_disabled,
    )
    if save_disabled:
        st.caption(f"Saved as run #{st.session_state.get('last_run_id')}.")
    else:
        estimated_rows = len(res['users_df']) + len(res.get('events_df', []))
        st.caption(f"Not saved yet · about {estimated_rows:,} rows.")

if save_current_run:
    save_status = st.sidebar.empty()
    with st.spinner("💾 Saving current simulation to Turso…"):
        _save_label = (
            f"{active_cfg.scenario} · {active_cfg.seed_users:,} users · "
            f"{pd.Timestamp.now().strftime('%H:%M')}"
        )
        try:
            _run_id = db_layer.save_run(
                res,
                label=_save_label,
                replace_all=True,
                progress_callback=lambda msg: save_status.caption(f"💾 {msg}…"),
            )
        except Exception as exc:
            st.sidebar.error(f"Could not save to Turso: {exc}")
        else:
            save_status.empty()
            st.session_state['last_run_id'] = _run_id
            st.session_state['last_saved_fingerprint'] = active_run_fp
            st.sidebar.success(f"Saved as run #{_run_id}.")

# ── Header ────────────────────────────────────────────────────
_sc_colors = {'Pessimistic': '#DC2626', 'Realistic': '#0066CC', 'Optimistic': '#16A34A'}
_sc_color  = _sc_colors[active_cfg.scenario]
st.markdown(
    f"""
    <div style='border-bottom:1px solid #1E2D42;padding-bottom:14px;margin-bottom:4px'>
      <div style='display:flex;align-items:center;gap:16px;flex-wrap:wrap'>
        <div>
          <span style='font-size:1.5rem;font-weight:700;color:#E2E8F0;
                        letter-spacing:-.025em'>EngageIQ</span>
          <span style='font-size:.75rem;color:#4A5568;margin-left:8px;
                        font-weight:500;letter-spacing:.01em'>Campaign Intelligence</span>
        </div>
        <div style='display:flex;gap:8px;flex-wrap:wrap;margin-left:auto'>
          <span style='background:#131B28;border:1px solid {_sc_color};
                       color:{_sc_color};border-radius:4px;
                       padding:3px 10px;font-size:.70rem;font-weight:700;
                       letter-spacing:.06em'>{active_cfg.scenario.upper()}</span>
          <span style='background:#131B28;border:1px solid #1E2D42;
                       color:#94A3B8;border-radius:4px;
                       padding:3px 10px;font-size:.70rem;font-weight:500'>
            {display_seed_users:,} seed users</span>
          <span style='background:#131B28;border:1px solid #1E2D42;
                       color:#94A3B8;border-radius:4px;
                       padding:3px 10px;font-size:.70rem;font-weight:500'>
            {selected_campaign_count} campaign{'s' if selected_campaign_count != 1 else ''}</span>
          <span style='background:#131B28;border:1px solid #1E2D42;
                       color:#94A3B8;border-radius:4px;
                       padding:3px 10px;font-size:.70rem;font-weight:500'>
            {display_campaign_days}d horizon</span>
          <span style='background:#0066CC;color:#fff;border-radius:4px;
                       padding:3px 10px;font-size:.70rem;font-weight:600'>
            K = {kf} &nbsp;·&nbsp; {fmt_n(N)} users</span>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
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

# ── Shared helpers dict passed to every tab ───────────────────
helpers = dict(
    fmt_n=fmt_n,
    fairness_badge=fairness_badge,
    PLOT_LAYOUT=PLOT_LAYOUT,
    axis_style=axis_style,
    rgba=rgba,
    PALETTE=PALETTE,
    SEG_NAMES=SEG_NAMES,
    SEG_COLORS=SEG_COLORS,
    PERSONA_NAMES=PERSONA_NAMES,
    PERSONA_COLORS=PERSONA_COLORS,
    TIER_COLORS=TIER_COLORS,
    run_scenarios_fn=run_scenarios,
    scenario_results=scenario_results,
    active_run_fingerprint=active_run_fp,
)

render_tab1(t1, res, active_cfg, helpers)
render_tab2(t2, res, active_cfg, helpers)
render_tab3(t3, res, active_cfg, helpers)
render_tab4(t4, res, active_cfg, helpers)
render_tab5(t5, res, active_cfg, helpers)
render_tab6(t6, res, active_cfg, helpers)
render_tab7(t7, res, active_cfg, helpers)
