"""
tabs/tab4_prizes.py
TAB 4 — Prize Funnel & Fairness
"""

import numpy as np
import streamlit as st
import plotly.graph_objects as go

from simulation import MAX_RAFFLE_TICKETS_PER_PRIZE, TIER_COLORS, lorenz_curve


def render_tab4(tab, res, cfg, helpers):
    fairness_badge = helpers['fairness_badge']
    rgba           = helpers['rgba']
    PLOT_LAYOUT    = helpers['PLOT_LAYOUT']
    axis_style     = helpers['axis_style']

    users_df  = res['users_df']
    raffle_df = res['raffle_df']

    th_shoot = cfg.thresh_shooting_spot

    with tab:
        st.subheader("🎟️ Prize Funnel — Eligibility & Fairness Analysis")
        st.caption(
            "Raffle eligibility requires both enough points **and** completing the primary campaign tasks "
            "(trailer, teaser, promo, movie invite task). Sharing and clicks still earn points but do not block entry. "
            f"Each user can enter up to **{MAX_RAFFLE_TICKETS_PER_PRIZE} tickets** per prize raffle."
        )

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
        raffle_df = raffle_df.sort_values(
            [col for col in ['campaign_name', 'prize_day'] if col in raffle_df.columns],
            kind='stable',
        ) if 'prize_day' in raffle_df.columns else raffle_df
        score_cols = ['prize', 'threshold', 'n_winners', 'n_eligible', 'eligible_pct',
                      'total_tickets', 'gini', 'fairness_score', 'days_to_reach']
        if 'prize_day' in raffle_df.columns:
            score_cols.insert(1, 'prize_day')
        if 'n_blocked_by_tasks' in raffle_df.columns:
            score_cols.insert(4, 'n_blocked_by_tasks')
        disp = raffle_df[score_cols].copy()
        col_names = ['Prize', 'Threshold (pts)', 'Winners', 'Eligible Users', 'Eligible %',
                     'Total Tickets', 'Gini', 'Fairness Score', 'Est. Days to Reach']
        if 'prize_day' in raffle_df.columns:
            col_names.insert(1, 'Draw Day')
        if 'n_blocked_by_tasks' in raffle_df.columns:
            col_names.insert(4, 'Blocked (pts only)')
        disp.columns = col_names
        disp['Fairness Score']   = disp['Fairness Score'].apply(fairness_badge)
        disp['Threshold (pts)']  = disp['Threshold (pts)'].apply(lambda v: f"{v:,}")
        if 'Draw Day' in disp.columns:
            disp['Draw Day'] = disp['Draw Day'].apply(lambda v: f"Day {int(v)}")
        disp['Eligible Users']   = disp['Eligible Users'].apply(lambda v: f"{v:,}")
        if 'Blocked (pts only)' in disp.columns:
            disp['Blocked (pts only)'] = disp['Blocked (pts only)'].apply(lambda v: f"{int(v):,}")
        disp['Total Tickets']    = disp['Total Tickets'].apply(lambda v: f"{v:,}")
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
            thresh    = prize_row['threshold']
            elig_mask = users_df['total_pts'] >= thresh
            if 'campaign_tasks_complete' in users_df.columns:
                elig_mask &= users_df['campaign_tasks_complete']
            elig_pts  = users_df.loc[elig_mask, 'total_pts'].values
            if len(elig_pts) > 0:
                tickets  = np.minimum(np.floor(elig_pts / thresh), MAX_RAFFLE_TICKETS_PER_PRIZE)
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

        sw_df = raffle_df.copy()
        sw_df['n_keep_points'] = (sw_df['n_eligible'] - sw_df['n_actual_winners']).clip(lower=0)
        group_col = 'campaign_name' if 'campaign_name' in sw_df.columns else None
        if group_col:
            summary = sw_df.groupby(group_col).agg(
                eligible_users=('n_eligible', 'sum'),
                winners=('n_actual_winners', 'sum'),
                keep_points=('n_keep_points', 'sum'),
            ).reset_index()
            summary['Winner %'] = (
                summary['winners'] / summary['eligible_users'].clip(lower=1) * 100
            ).round(1)
            summary = summary.rename(columns={
                'campaign_name': 'Movie Campaign',
                'eligible_users': 'Eligible Entries',
                'winners': 'Winners',
                'keep_points': 'Keep Points',
            })
            for col in ['Eligible Entries', 'Winners', 'Keep Points']:
                summary[col] = summary[col].apply(lambda value: f"{int(value):,}")
            summary['Winner %'] = summary['Winner %'].apply(lambda value: f"{value:.1f}%")
            st.dataframe(summary, use_container_width=True, hide_index=True)
            st.caption("Compact view: totals across all prizes in each movie campaign.")
        else:
            summary = sw_df[['prize', 'n_eligible', 'n_actual_winners', 'n_keep_points']].rename(columns={
                'prize': 'Prize',
                'n_eligible': 'Eligible Entries',
                'n_actual_winners': 'Winners',
                'n_keep_points': 'Keep Points',
            })
            for col in ['Eligible Entries', 'Winners', 'Keep Points']:
                summary[col] = summary[col].apply(lambda value: f"{int(value):,}")
            st.dataframe(summary, use_container_width=True, hide_index=True)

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
