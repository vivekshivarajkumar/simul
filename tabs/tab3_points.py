"""
tabs/tab3_points.py
TAB 3 — Points Engine
"""

import streamlit as st
import plotly.graph_objects as go

from simulation import SEG_NAMES, SEG_COLORS, PERSONA_NAMES, PERSONA_COLORS


def render_tab3(tab, res, cfg, helpers):
    fmt_n       = helpers['fmt_n']
    rgba        = helpers['rgba']
    PLOT_LAYOUT = helpers['PLOT_LAYOUT']
    axis_style  = helpers['axis_style']
    PALETTE     = helpers['PALETTE']

    users_df   = res['users_df']
    campaign_users_df = res.get('campaign_users_df')
    points_df = campaign_users_df if campaign_users_df is not None else users_df
    N          = len(points_df)
    gamer_pct  = cfg.gamer_pct

    with tab:
        st.subheader("🎯 Points Engine — Campaign-Specific")
        st.caption(
            "This view focuses on movie campaign tasks: trailer, teaser, promo, sharing, link clicks, "
            "verified UGC social posts, and the movie invite task. Global tasks like login, quiz, streaks, push, and referral bonuses "
            "are intentionally excluded here."
        )

        action_labels = [
            'Trailer Watch', 'Teaser Watch', 'Promo Watch',
            'Share Content', 'Link Clicks', 'Verified UGC Post', 'Movie Invite Task',
        ]
        action_cols = [
            'pts_trailer', 'pts_teaser', 'pts_promo',
            'pts_share', 'pts_clicks', 'pts_ugc', 'pts_invite_task',
        ]
        action_pairs = [
            (label, col)
            for label, col in zip(action_labels, action_cols)
            if col in points_df.columns
        ]
        action_labels = [label for label, _ in action_pairs]
        action_cols = [col for _, col in action_pairs]
        points_df = points_df.copy()
        points_df['campaign_task_points'] = points_df[action_cols].sum(axis=1)

        if 'campaign_name' in points_df.columns:
            campaign_names = points_df['campaign_name'].drop_duplicates().tolist()

            campaign_totals = points_df.groupby('campaign_name')[action_cols].sum()
            campaign_avgs = points_df.groupby('campaign_name')[action_cols].mean()

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure()
                for i, (label, col) in enumerate(zip(action_labels, action_cols)):
                    fig.add_trace(go.Bar(
                        name=label,
                        x=campaign_totals.index,
                        y=campaign_totals[col],
                        marker_color=PALETTE[i % len(PALETTE)],
                        text=[fmt_n(v) for v in campaign_totals[col]],
                        textposition='auto',
                    ))
                fig.update_layout(
                    **PLOT_LAYOUT, height=340, barmode='stack',
                    title="Campaign Task Points by Movie",
                    xaxis=dict(**axis_style()),
                    yaxis=dict(title="Total Points", **axis_style()),
                )
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                fig2 = go.Figure()
                for i, (label, col) in enumerate(zip(action_labels, action_cols)):
                    fig2.add_trace(go.Bar(
                        name=label,
                        x=campaign_avgs.index,
                        y=campaign_avgs[col],
                        marker_color=rgba(PALETTE[i % len(PALETTE)], 0.7),
                        text=[f"{v:,.0f}" for v in campaign_avgs[col]],
                        textposition='auto',
                    ))
                fig2.update_layout(
                    **PLOT_LAYOUT, height=340, barmode='stack',
                    title="Avg Campaign Task Points per User",
                    xaxis=dict(**axis_style()),
                    yaxis=dict(title="Avg Points", **axis_style()),
                )
                st.plotly_chart(fig2, use_container_width=True)

            selected_campaign = st.selectbox(
                "Campaign detail",
                campaign_names,
            )
            detail_df = points_df[points_df['campaign_name'] == selected_campaign].copy()
        else:
            detail_df = points_df
            action_totals = [detail_df[c].sum() for c in action_cols]
            action_avgs = [detail_df[c].mean() for c in action_cols]

            c1, c2 = st.columns(2)
            with c1:
                fig = go.Figure(go.Bar(
                    x=action_totals,
                    y=action_labels,
                    orientation='h',
                    marker=dict(color=PALETTE[:len(action_labels)], line_width=0),
                    text=[fmt_n(v) for v in action_totals],
                    textposition='auto',
                ))
                fig.update_layout(
                    **PLOT_LAYOUT, height=320,
                    title="Campaign Task Points by Action",
                    xaxis=dict(title="Total Points", **axis_style()),
                    yaxis=dict(**axis_style()),
                    showlegend=False,
                )
                st.plotly_chart(fig, use_container_width=True)

            with c2:
                fig2 = go.Figure(go.Bar(
                    x=action_avgs,
                    y=action_labels,
                    orientation='h',
                    marker=dict(color=[rgba(c, 0.67) for c in PALETTE[:len(action_labels)]], line_width=0),
                    text=[f"{v:,.0f}" for v in action_avgs],
                    textposition='auto',
                ))
                fig2.update_layout(
                    **PLOT_LAYOUT, height=320,
                    title="Avg Campaign Task Points per User",
                    xaxis=dict(title="Avg Points", **axis_style()),
                    yaxis=dict(**axis_style()),
                    showlegend=False,
                )
                st.plotly_chart(fig2, use_container_width=True)

        # Segment summary
        st.subheader("📦 Avg Campaign Points by Segment")
        segment_summary = (
            detail_df.groupby('segment')
            .agg(
                avg_points=('campaign_task_points', 'mean'),
                users=('user_id', 'count'),
            )
            .reindex(SEG_NAMES)
            .dropna()
            .reset_index()
        )
        fig3 = go.Figure(go.Bar(
            x=segment_summary['segment'],
            y=segment_summary['avg_points'],
            marker_color=[
                rgba(SEG_COLORS[SEG_NAMES.index(seg)], 0.8)
                for seg in segment_summary['segment']
            ],
            text=[
                f"{avg:,.0f} pts<br>{int(users):,} users"
                for avg, users in zip(segment_summary['avg_points'], segment_summary['users'])
            ],
            textposition='auto',
        ))
        fig3.update_layout(**PLOT_LAYOUT, height=320,
                           title="Average campaign-task points per user",
                           yaxis=dict(title="Avg Campaign Points", **axis_style()),
                           xaxis=dict(title="User Segment", **axis_style()),
                           showlegend=False)
        st.plotly_chart(fig3, use_container_width=True)
        st.caption("Higher bars mean that segment is earning more campaign-specific points on average.")

        # Sharer persona breakdown
        c3, c4 = st.columns(2)
        with c3:
            st.subheader("📤 Sharer Persona Mix")
            persona_counts = detail_df['persona'].value_counts()
            fig4 = go.Figure(go.Pie(
                labels=persona_counts.index, values=persona_counts.values,
                marker_colors=[rgba(PERSONA_COLORS[PERSONA_NAMES.index(p)], 0.8)
                               for p in persona_counts.index],
                hole=0.6, textfont_size=10,
            ))
            fig4.update_layout(**PLOT_LAYOUT, height=250, showlegend=True)
            st.plotly_chart(fig4, use_container_width=True)

        with c4:
            st.subheader("⚡ Avg Campaign Points: Persona vs. Segment")
            pivot = detail_df.groupby(['segment', 'persona'])['campaign_task_points'].mean().reset_index()
            pivot_wide = pivot.pivot(index='segment', columns='persona', values='campaign_task_points').fillna(0)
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
                               yaxis=dict(title="Avg Campaign Points", **axis_style()))
            st.plotly_chart(fig5, use_container_width=True)

        # Gamer impact
        if gamer_pct > 0:
            st.subheader("🎮 Gamer Impact Analysis")
            gamer_df   = detail_df[detail_df['is_gamer']]
            normal_df  = detail_df[~detail_df['is_gamer']]
            g1, g2, g3 = st.columns(3)
            g1.metric("👾 Gamer Users",        fmt_n(len(gamer_df)),
                      f"{len(gamer_df)/max(len(detail_df), 1)*100:.1f}% of selected campaign")
            g2.metric("⚡ Avg Campaign Pts (Gamers)",   f"{gamer_df['campaign_task_points'].mean():,.0f}")
            g3.metric("📊 Avg Campaign Pts (Normal)",   f"{normal_df['campaign_task_points'].mean():,.0f}")

            share_of_click_pts = gamer_df['pts_clicks'].sum() / max(detail_df['pts_clicks'].sum(), 1) * 100
            if share_of_click_pts > 30:
                st.warning(f"⚠️ Gamers hold **{share_of_click_pts:.0f}%** of all click-based points. "
                           f"Consider adding click rate-limiting to prevent abuse.")
