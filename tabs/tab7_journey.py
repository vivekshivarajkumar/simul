"""
tabs/tab7_journey.py
TAB 7 — User Journey (Story Mode + DB explorer)
"""

import os
import random
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

import db as db_layer
import journey_story
from simulation import SEG_NAMES, SEG_COLORS
from simulation import TIER_COLORS


def render_tab7(tab, res, cfg, helpers):
    PLOT_LAYOUT = helpers['PLOT_LAYOUT']
    axis_style  = helpers['axis_style']

    users_df        = res['users_df']
    events_df       = res['events_df']
    referrer_series = res['referrer_series']
    N               = res['n_total']

    with tab:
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
            story_uid = random.randint(0, N - 1)

        with jc3:
            u        = users_df.iloc[int(story_uid)]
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
                    "Enter User ID for full journey",
                    min_value=0,
                    max_value=int(search_df['user_id'].max()),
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
