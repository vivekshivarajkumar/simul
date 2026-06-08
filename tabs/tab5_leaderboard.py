"""
tabs/tab5_leaderboard.py
TAB 5 — Leaderboard
"""

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from simulation import SEG_NAMES, SEG_COLORS


def _period_join_stats(lb_item: dict, period_days: int) -> dict:
    """Return how many leaderboard users joined within this leaderboard period."""
    day_end = int(lb_item['day_end'])
    day_start = day_end - period_days + 1
    join_days = [int(day) for day in lb_item.get('join_days', [])]
    # join_day is zero-based in the simulation, while day_end is display/day-number based.
    joined_in_period = [
        day for day in join_days
        if day_start <= day + 1 <= day_end
    ]
    total = len(join_days)
    pct = len(joined_in_period) / max(total, 1) * 100
    return {
        'day_start': day_start,
        'day_end': day_end,
        'count': len(joined_in_period),
        'total': total,
        'pct': pct,
    }


def render_tab5(tab, res, cfg, helpers):
    PLOT_LAYOUT = helpers['PLOT_LAYOUT']
    axis_style  = helpers['axis_style']
    PALETTE     = helpers['PALETTE']

    users_df   = res['users_df']
    weekly_lb  = res['weekly_lb']
    monthly_lb = res['monthly_lb']
    alltime_lb = res['alltime_lb']
    fairness   = res['fairness']

    with tab:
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
                    'Rank':       range(1, len(wk['user_ids']) + 1),
                    'User ID':    [f"#{u}" for u in wk['user_ids']],
                    'Segment':    wk['segments'],
                    'Gen':        [f"G{g}" for g in wk['gens']],
                    'Joined Day': wk['join_days'],
                    'Week Points': [f"{p:,.0f}" for p in wk['points']],
                })
                wk_stats = _period_join_stats(wk, 7)
                m1, m2 = st.columns(2)
                m1.metric(
                    "Joined This Week",
                    f"{wk_stats['pct']:.1f}%",
                    f"{wk_stats['count']} of Top-{wk_stats['total']} · Days {wk_stats['day_start']}-{wk_stats['day_end']}",
                )
                m2.metric(
                    "Existing Users",
                    f"{100 - wk_stats['pct']:.1f}%",
                    f"{wk_stats['total'] - wk_stats['count']} of Top-{wk_stats['total']}",
                )
                st.dataframe(wk_df, use_container_width=True, hide_index=True)
                seg_counts = pd.Series(wk['segments']).value_counts()
                fig = go.Figure(go.Bar(
                    x=seg_counts.index, y=seg_counts.values,
                    marker_color=[seg_color_map.get(s, '#6381ff') for s in seg_counts.index],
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
                    'Rank':        range(1, len(mo['user_ids']) + 1),
                    'User ID':     [f"#{u}" for u in mo['user_ids']],
                    'Segment':     mo['segments'],
                    'Gen':         [f"G{g}" for g in mo['gens']],
                    'Joined Day':  mo['join_days'],
                    'Month Points': [f"{p:,.0f}" for p in mo['points']],
                })
                mo_stats = _period_join_stats(mo, 30)
                m1, m2 = st.columns(2)
                m1.metric(
                    "Joined This Month",
                    f"{mo_stats['pct']:.1f}%",
                    f"{mo_stats['count']} of Top-{mo_stats['total']} · Days {mo_stats['day_start']}-{mo_stats['day_end']}",
                )
                m2.metric(
                    "Existing Users",
                    f"{100 - mo_stats['pct']:.1f}%",
                    f"{mo_stats['total'] - mo_stats['count']} of Top-{mo_stats['total']}",
                )
                st.dataframe(mo_df, use_container_width=True, hide_index=True)

        with lb_tab3:
            at    = alltime_lb
            at_df = pd.DataFrame({
                'Rank':            range(1, len(at['user_ids']) + 1),
                'User ID':         [f"#{u}" for u in at['user_ids']],
                'Segment':         at['segments'],
                'Gen':             [f"G{g}" for g in at['gens']],
                'Joined Day':      at['join_days'],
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
            compete on an equal footing. This view shows what share of each Top-20 joined in that same week or month.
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

            weekly_join_stats = [
                {
                    'period': f"Week {wk['week']}",
                    'pct': _period_join_stats(wk, 7)['pct'],
                    'count': _period_join_stats(wk, 7)['count'],
                }
                for wk in weekly_lb
            ]
            monthly_join_stats = [
                {
                    'period': f"Month {mo['month']}",
                    'pct': _period_join_stats(mo, 30)['pct'],
                    'count': _period_join_stats(mo, 30)['count'],
                }
                for mo in monthly_lb
            ]

            if weekly_join_stats:
                weekly_df = pd.DataFrame(weekly_join_stats)
                fig_w = go.Figure(go.Bar(
                    x=weekly_df['period'],
                    y=weekly_df['pct'],
                    text=weekly_df['pct'].apply(lambda value: f"{value:.1f}%"),
                    textposition='outside',
                    marker_color='#6381ff',
                    marker_line_width=0,
                ))
                fig_w.update_layout(**PLOT_LAYOUT, height=260,
                                    title="Top-20 Share Joined During Same Week",
                                    xaxis=dict(title="Leaderboard Week", **axis_style()),
                                    yaxis=dict(title="% of Top-20", range=[0, 100], **axis_style()),
                                    showlegend=False)
                st.plotly_chart(fig_w, use_container_width=True)

            if monthly_join_stats:
                monthly_df = pd.DataFrame(monthly_join_stats)
                fig_m = go.Figure(go.Bar(
                    x=monthly_df['period'],
                    y=monthly_df['pct'],
                    text=monthly_df['pct'].apply(lambda value: f"{value:.1f}%"),
                    textposition='outside',
                    marker_color='#10d9a0',
                    marker_line_width=0,
                ))
                fig_m.update_layout(**PLOT_LAYOUT, height=260,
                                    title="Top-20 Share Joined During Same Month",
                                    xaxis=dict(title="Leaderboard Month", **axis_style()),
                                    yaxis=dict(title="% of Top-20", range=[0, 100], **axis_style()),
                                    showlegend=False)
                st.plotly_chart(fig_m, use_container_width=True)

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
