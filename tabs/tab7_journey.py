"""
tabs/tab7_journey.py
TAB 7 — User Journey (Story Mode + DB explorer)
"""

import random
import inspect
import pandas as pd
import streamlit as st
import db as db_layer
import journey_story
from simulation import DEFAULT_MOVIE_CAMPAIGNS, SEG_NAMES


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
            seg_days = int((events_df['user_id'] == story_uid).sum())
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
        story_kwargs = dict(
            user_id=int(story_uid),
            users_df=users_df,
            events_df=events_df,
            referrer_series=referrer_series,
            PLOT_LAYOUT=PLOT_LAYOUT,
            axis_style=axis_style,
        )
        if 'campaign_defs' in inspect.signature(journey_story.render_user_story).parameters:
            story_kwargs['campaign_defs'] = DEFAULT_MOVIE_CAMPAIGNS
        journey_story.render_user_story(**story_kwargs)

        st.divider()

        # ── Turso saved-run explorer ──────────────────────────────
        st.caption(
            "Saved-run explorer uses Turso. Load it only when needed so the main dashboard stays fast."
        )
        load_saved_runs = st.button(
            "Load Saved Runs from Turso",
            type="secondary",
            use_container_width=True,
        )
        if load_saved_runs:
            with st.spinner("Loading saved runs from Turso…"):
                try:
                    run_list = db_layer.list_runs()
                except RuntimeError as exc:
                    st.info(str(exc))
                    run_list = pd.DataFrame()
        else:
            run_list = pd.DataFrame()

        if len(run_list) == 0:
            if load_saved_runs:
                st.info("No saved Turso run found.")
            else:
                st.info("Click the button above to load saved Turso runs.")
        else:
            latest = run_list.iloc[0]
            st.caption(
                f"Saved run **#{int(latest['run_id'])}** — {latest['label']} "
                f"({int(latest['total_users']):,} users)"
            )
            sel_run_id = int(latest['run_id'])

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
