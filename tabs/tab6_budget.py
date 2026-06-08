"""
tabs/tab6_budget.py
TAB 6 — Budget & ROI
"""

import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from simulation import TIER_COLORS


def render_tab6(tab, res, cfg, helpers):
    rgba        = helpers['rgba']
    PLOT_LAYOUT = helpers['PLOT_LAYOUT']
    axis_style  = helpers['axis_style']

    users_df  = res['users_df']
    raffle_df = res['raffle_df']
    N         = res['n_total']

    seed_users = cfg.seed_users

    with tab:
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
                'Prize':              row['prize'],
                'Tier':               row['tier'].title(),
                'Winners':            n_win,
                'Value / Winner (₹)': f"₹{unit_val:,}",
                'Total Cost (₹)':     total,
            })

        budget_df          = pd.DataFrame(budget_rows)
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
            ("Paid Acquisition", paid_acquisition,   '#6381ff'),
            ("Prize Budget",     total_prize_budget,  '#f59e0b'),
            ("Total",            total_investment,    '#10d9a0'),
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
