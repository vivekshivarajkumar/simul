"""
tabs/tab2_viral.py
TAB 2 — Viral Growth
"""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulation import SEG_NAMES, SEG_COLORS


def render_tab2(tab, res, cfg, helpers):
    fmt_n       = helpers['fmt_n']
    rgba        = helpers['rgba']
    PLOT_LAYOUT = helpers['PLOT_LAYOUT']
    axis_style  = helpers['axis_style']
    PALETTE     = helpers['PALETTE']

    users_df = res['users_df']
    daily_df = res['daily_df']
    ref_gen  = res['ref_gen_df']
    N        = res['n_total']
    kf       = res['k_factor']

    seed_users = cfg.seed_users
    scenario   = cfg.scenario

    with tab:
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

        fig4 = make_subplots(rows=1, cols=2, specs=[[{'type': 'pie'}, {'type': 'pie'}]],
                             subplot_titles=['Seed Users', 'Referred Users'])
        for i, (seg_data, title) in enumerate([(seed_segs, 'Seed'), (ref_segs, 'Referred')]):
            fig4.add_trace(go.Pie(
                labels=seg_data.index, values=seg_data.values,
                marker_colors=[rgba(SEG_COLORS[SEG_NAMES.index(n)], 0.8)
                               for n in seg_data.index],
                hole=0.55, textposition='outside', textfont_size=9,
            ), row=1, col=i + 1)
        fig4.update_layout(**PLOT_LAYOUT, height=280, showlegend=True)
        st.plotly_chart(fig4, use_container_width=True)
