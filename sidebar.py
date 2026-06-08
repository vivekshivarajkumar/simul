"""
sidebar.py
All st.sidebar code extracted from app.py.
Returns a dict with every sidebar value needed to build SimConfig.
"""

import streamlit as st
import numpy as np

from simulation import DEFAULT_MOVIE_CAMPAIGNS, ScenarioParams, SCENARIO_PARAMS as _SP


def render_sidebar() -> dict:
    """Render the full sidebar and return all parameter values as a dict."""

    with st.sidebar:
        st.markdown(
            """
            <div style='padding:10px 4px 8px;border-bottom:1px solid #1E2D42;margin-bottom:4px'>
              <div style='font-size:1.2rem;font-weight:700;color:#E2E8F0;
                          letter-spacing:-.02em'>EngageIQ</div>
              <div style='font-size:.68rem;color:#4A5568;margin-top:2px;
                          font-weight:500;letter-spacing:.02em'>
                Campaign Intelligence Platform
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)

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

            campaign_days = 90
            st.caption("Each movie campaign runs for **90 days**.")
            campaign_options = {
                f"{campaign.movie_name} · Day {campaign.start_day + 1}-{campaign.start_day + campaign.duration_days}":
                    campaign.campaign_id
                for campaign in DEFAULT_MOVIE_CAMPAIGNS
            }
            selected_campaign_labels = st.multiselect(
                "Enabled Movie Campaigns",
                options=list(campaign_options.keys()),
                default=[list(campaign_options.keys())[0]],
                help="Each selected movie runs as a 90-day campaign. Starts are spaced 60 days apart, so campaigns overlap.",
            )
            if not selected_campaign_labels:
                st.error("Select at least one movie campaign.")
                st.stop()
            active_campaign_ids = tuple(campaign_options[label] for label in selected_campaign_labels)
            scenario      = st.selectbox("Scenario", ["Pessimistic", "Realistic", "Optimistic"], index=1)
            rand_seed     = st.number_input("Random Seed", 1, 99999, 42, 1)

        # ── Scenario Fine-Tuning (pre-filled from selected scenario) ──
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

        with st.expander("📉 Engagement Decay", expanded=False):
            engagement_decay_enabled = st.checkbox(
                "Enable engagement decay / reactivation",
                value=True,
                help="Users decay by one segment after 7, 14, and 30 inactive days. Strong activity moves them up one segment.",
            )
            st.caption(
                "Segments can now change over time: Super Fan → Engaged → Casual → Passive → Dormant "
                "when inactive, and the reverse when users show strong activity."
            )

        with st.expander("🌐 Global Tasks"):
            st.caption("App-wide actions — not tied to a specific movie campaign.")
            pts_push       = st.slider("Push Notification (one-time)", 0, 500, 50, 10)
            pts_login      = st.slider("Daily Login",                  10, 500, 100, 10)
            pts_referral   = st.slider("Referral Bonus (each party)",  50, 1000, 200, 25)

        with st.expander("🎬 Campaign Tasks"):
            st.caption(
                "Per-movie actions. Trailer, teaser, promo, and the movie invite task are "
                "required for that movie's raffles."
            )
            pts_trailer    = st.slider("Watch Full Trailer",           50, 1000, 250, 25)
            pts_teaser     = st.slider("Watch Teaser",                 50, 1000, 250, 25)
            pts_promo      = st.slider("Watch Promo",                    50, 1000, 250, 25)
            pts_share      = st.slider("Share Content (per share)",    5, 200, 30, 5)
            pts_ugc        = st.slider(
                "Verified UGC Social Post (optional)",
                0, 5_000, 1_000, 100,
                help=(
                    "Optional campaign task, not required for raffles. Users may submit multiple posts, "
                    "but points are awarded only when verified. Platforms: Instagram, YouTube Shorts, "
                    "Facebook, X, Reddit, ShareChat."
                ),
            )

        with st.expander("✅ Primary Task Completion Rates"):
            st.caption(
                "Direct assumptions for how many users complete each primary campaign task by the end of a movie campaign."
            )
            cr1, cr2 = st.columns(2)
            with cr1:
                trailer_completion_rate = st.slider("Trailer completion (%)", 0, 100, 55, 5) / 100
                teaser_completion_rate  = st.slider("Teaser completion (%)",  0, 100, 50, 5) / 100
            with cr2:
                promo_completion_rate   = st.slider("Promo completion (%)",   0, 100, 45, 5) / 100
                invite_task_completion_rate = st.slider("Invite task completion (%)", 0, 100, 85, 5) / 100
            ugc_completion_rate = st.slider(
                "UGC submission volume (%)",
                0, 100, 20, 2,
                help="Expected UGC submissions per 100 users over a movie campaign. Users can submit more than once.",
            ) / 100
            ugc_verification_rate = st.slider(
                "UGC verification approval (%)",
                0, 100, 20, 5,
                help="Most submissions are rejected because accounts are private, unmapped, non-user accounts, or posts are invalid.",
            ) / 100

        with st.expander("🌀 Streak Bonuses (Global)"):
            pts_s7  = st.slider("7-Day Streak Bonus",   0, 5_000, 500, 100)
            pts_s15 = st.slider("15-Day Streak Bonus",  0, 10_000, 1_500, 250)
            pts_s30 = st.slider("30-Day Streak Bonus",  0, 20_000, 5_000, 500)

        with st.expander("🧠 Daily Quiz (Global)"):
            st.caption(
                "Global task — runs every day. Only logged-in users can participate. "
                "Each question defaults to **100 points**."
            )

            qz1, qz2 = st.columns(2)
            with qz1:
                quiz_per_day = st.slider(
                    "Quizzes per day", 0, 4, 1, 1,
                    help="How many separate quizzes run each day (0 = disabled)",
                )
            with qz2:
                quiz_part_rate = st.slider(
                    "Participation rate (%)", 5, 100, 30, 5,
                    help="% of logged-in users who attempt each quiz",
                ) / 100

            n_questions = st.slider("Questions per quiz", 1, 5, 4, 1)

            st.markdown(
                "<div style='font-size:.75rem;color:#64748B;margin:6px 0 4px'>" \
                "Points per question:</div>",
                unsafe_allow_html=True,
            )

            _defaults = [100, 100, 100, 100, 100]
            _q_cols   = st.columns(n_questions)
            quiz_q_pts = []
            for qi in range(n_questions):
                v = _q_cols[qi].number_input(
                    f"Q{qi+1}",
                    min_value=0, max_value=10_000,
                    value=_defaults[qi],
                    step=50,
                    key=f"quiz_q{qi+1}_pts",
                )
                quiz_q_pts.append(v)

            _total_quiz = quiz_per_day * sum(quiz_q_pts)
            st.caption(
                f"Max pts/day per user: **{_total_quiz:,}** "
                f"({quiz_per_day} quiz{'zes' if quiz_per_day != 1 else ''} × "
                f"{sum(quiz_q_pts):,} pts if all correct)"
            )

        with st.expander("🔗 Campaign Click Points (per click on shared link)"):
            pts_click_tr   = st.slider("Trailer Link Click",  5, 200, 50, 5)
            pts_click_ts   = st.slider("Teaser Link Click",   5, 150, 30, 5)
            pts_click_po   = st.slider("Poster Link Click",   1, 100, 15, 5)
            pts_click_pr   = st.slider("Promo Link Click",    1, 100, 20, 5)

        with st.expander("🤝 Referral Settings"):
            st.caption(
                "📌 Referred users get a join bonus on install. Referrers earn their bonus only after "
                "that friend completes at least one primary movie campaign task."
            )
            ref_conv = st.slider(
                "Referral → Install Rate (%)",
                min_value=10, max_value=90, value=50, step=5,
                help="Out of everyone who receives a referral link, what % actually installs the app? "
                     "The new user gets the join bonus on install; the referrer bonus is quality-gated.",
            ) / 100
            invite_task_required = st.slider(
                "Invite Task: Friends Required (this movie)",
                min_value=1, max_value=20, value=5, step=1,
                help="Invite sends needed to complete this movie's invite task; installs are tracked separately as referrals.",
            )
            pts_invite_task = st.slider(
                "Invite Task Completion Bonus (this movie)",
                min_value=0, max_value=10_000, value=1_500, step=250,
                help="One-time points when the user sends the required movie invites.",
            )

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
            gamer_mult = st.slider(
                "Click Multiplier for Gamers", 1, 50, 10, 1,
                help="Applied before the hard cap of 100 clicks per shared link.",
            )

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
        if 'last_run_id' in st.session_state:
            st.caption(
                f"💾 Last saved run_id **{st.session_state['last_run_id']}**"
            )
        else:
            st.caption("💾 Runs are saved to Turso from the dashboard button.")

    return dict(
        seed_users=seed_users,
        campaign_days=campaign_days,
        active_campaign_ids=active_campaign_ids,
        scenario=scenario,
        rand_seed=rand_seed,
        custom_sp=custom_sp,
        pts_push=pts_push,
        pts_login=pts_login,
        pts_trailer=pts_trailer,
        pts_teaser=pts_teaser,
        pts_promo=pts_promo,
        pts_share=pts_share,
        pts_ugc=pts_ugc,
        trailer_completion_rate=trailer_completion_rate,
        teaser_completion_rate=teaser_completion_rate,
        promo_completion_rate=promo_completion_rate,
        invite_task_completion_rate=invite_task_completion_rate,
        ugc_completion_rate=ugc_completion_rate,
        ugc_verification_rate=ugc_verification_rate,
        pts_referral=pts_referral,
        pts_s7=pts_s7,
        pts_s15=pts_s15,
        pts_s30=pts_s30,
        pts_click_tr=pts_click_tr,
        pts_click_ts=pts_click_ts,
        pts_click_po=pts_click_po,
        pts_click_pr=pts_click_pr,
        ref_conv=ref_conv,
        invite_task_required=invite_task_required,
        pts_invite_task=pts_invite_task,
        th_ask_crew=th_ask_crew,
        th_tshirt=th_tshirt,
        th_screening=th_screening,
        th_success=th_success,
        th_meet=th_meet,
        th_audio=th_audio,
        th_hoodie=th_hoodie,
        th_premiere=th_premiere,
        th_signed_box=th_signed_box,
        th_shoot=th_shoot,
        win_ask_crew=win_ask_crew,
        win_tshirt=win_tshirt,
        win_screening=win_screening,
        win_success=win_success,
        win_meet=win_meet,
        win_audio=win_audio,
        win_hoodie=win_hoodie,
        win_premiere=win_premiere,
        win_signed=win_signed,
        win_shoot=win_shoot,
        gamer_pct=gamer_pct,
        gamer_mult=gamer_mult,
        tier_silver_cost=tier_silver_cost,
        tier_gold_cost=tier_gold_cost,
        tier_platinum_cost=tier_platinum_cost,
        tier_upgrade_rate=tier_upgrade_rate,
        quiz_per_day=quiz_per_day,
        quiz_part_rate=quiz_part_rate,
        quiz_q_pts=tuple(quiz_q_pts),
        engagement_decay_enabled=engagement_decay_enabled,
    )
