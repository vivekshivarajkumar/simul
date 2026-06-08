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
    N          = res['n_total']
    gamer_pct  = cfg.gamer_pct

    with tab:
        st.subheader("🎯 Points Engine — Where Are Points Coming From?")

        # Base actions — add Quiz only if it's enabled and contributed points
        action_labels = ['Login', 'Streak Bonus', 'Push Notif',
                         'Trailer Watch', 'Teaser Watch',
                         'Share Content', 'Link Clicks', 'Referral']
        action_cols   = ['pts_login', 'pts_streak', 'pts_push',
                         'pts_trailer', 'pts_teaser',
                         'pts_share', 'pts_clicks', 'pts_ref']

        if 'pts_quiz' in users_df.columns and users_df['pts_quiz'].sum() > 0:
            action_labels.append('Daily Quiz')
            action_cols.append('pts_quiz')

        if 'pts_invite_task' in users_df.columns and users_df['pts_invite_task'].sum() > 0:
            action_labels.append('Invite 5 Friends Task')
            action_cols.append('pts_invite_task')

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
            pivot = users_df.groupby(['segment', 'persona'])['total_pts'].mean().reset_index()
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
