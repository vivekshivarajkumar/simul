"""
tabs/tab1_overview.py
TAB 1 — Overview
"""

import streamlit as st
import plotly.graph_objects as go


def render_tab1(tab, res, cfg, helpers):
    fmt_n        = helpers['fmt_n']
    PLOT_LAYOUT  = helpers['PLOT_LAYOUT']
    axis_style   = helpers['axis_style']

    users_df  = res['users_df']
    daily_df  = res['daily_df']
    raffle_df = res['raffle_df']
    fairness  = res['fairness']
    N         = res['n_total']
    kf        = res['k_factor']

    seed_users    = cfg.seed_users
    scenario      = cfg.scenario
    th_tshirt     = cfg.thresh_tshirt
    th_ask_crew   = cfg.thresh_ask_crew
    th_screening  = cfg.thresh_private_screening
    th_hoodie     = cfg.thresh_hoodie
    th_premiere   = cfg.thresh_premiere
    th_shoot      = cfg.thresh_shooting_spot
    th_success    = cfg.thresh_success_party
    th_meet       = cfg.thresh_meet_greet
    th_audio      = cfg.thresh_audio_launch
    th_signed_box = cfg.thresh_signed_box
    win_tshirt    = cfg.win_tshirt
    win_ask_crew  = cfg.win_ask_crew
    win_hoodie    = cfg.win_hoodie
    win_screening = cfg.win_private_screening
    win_success   = cfg.win_success_party
    win_meet      = cfg.win_meet_greet
    win_audio     = cfg.win_audio_launch
    win_premiere  = cfg.win_premiere
    win_signed    = cfg.win_signed_box
    win_shoot     = cfg.win_shooting_spot

    scenario_results = helpers.get('scenario_results', {})
    run_scenarios_fn = helpers.get('run_scenarios_fn')
    active_run_fingerprint = helpers.get('active_run_fingerprint')

    with tab:
        campaigns_df = res.get('campaigns_df')
        if campaigns_df is not None and len(campaigns_df) > 0:
            st.subheader("🎬 Movie Campaign Schedule")
            schedule_df = campaigns_df.copy()
            schedule_df['Window'] = schedule_df.apply(
                lambda row: f"Day {int(row['start_day'])}-{int(row['end_day'])}",
                axis=1,
            )
            schedule_df['Total Users'] = schedule_df['total_users'].apply(lambda value: f"{int(value):,}")
            if 'referred_users' in schedule_df.columns:
                schedule_df['Referred Users'] = schedule_df['referred_users'].apply(lambda value: f"{int(value):,}")
            schedule_df['Total Points'] = schedule_df['total_points'].apply(lambda value: f"{int(value):,}")
            schedule_df['K-Factor'] = schedule_df['k_factor'].apply(lambda value: f"{float(value):.3f}")
            schedule_cols = ['campaign_name', 'Window']
            if 'Referred Users' in schedule_df.columns:
                schedule_cols.append('Referred Users')
            schedule_cols.extend(['Total Users', 'K-Factor', 'Total Points'])
            st.dataframe(
                schedule_df[schedule_cols]
                    .rename(columns={'campaign_name': 'Movie Campaign'}),
                use_container_width=True,
                hide_index=True,
            )

            task_cols = [f'completed_{i}_primary_tasks' for i in range(5)]
            if all(col in campaigns_df.columns for col in task_cols):
                st.subheader("✅ Primary Campaign Task Completion")
                task_df = campaigns_df[['campaign_name', 'total_users', 'completed_all_tasks_pct', *task_cols]].copy()
                for col in ['total_users', *task_cols]:
                    task_df[col] = task_df[col].apply(lambda value: f"{int(value):,}")
                task_df['completed_all_tasks_pct'] = task_df['completed_all_tasks_pct'].apply(lambda value: f"{float(value):.1f}%")
                task_df = task_df.rename(columns={
                    'campaign_name': 'Movie Campaign',
                    'total_users': 'Campaign Users',
                    'completed_all_tasks_pct': 'All 4 %',
                    **{f'completed_{i}_primary_tasks': f'{i} Primary' for i in range(5)},
                })
                st.dataframe(task_df, use_container_width=True, hide_index=True)
                st.caption(
                    "Buckets are exact counts: 0 Primary means no primary tasks done; 4 Primary means all four done. Primary tasks are trailer, teaser, promo, and movie invite task."
                )
            st.divider()

        # KPI row
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        total_pts_sum = users_df['total_pts'].sum()
        avg_pts       = users_df['total_pts'].mean()
        pct_2k        = (users_df['total_pts'] >= 2000).mean() * 100
        pct_5k        = (users_df['total_pts'] >= 5000).mean() * 100

        k1.metric("👥 Total Users", fmt_n(N), f"+{fmt_n(N - seed_users)} referrals")
        k2.metric("⚡ Total Points", fmt_n(int(total_pts_sum)))
        k3.metric("📊 Avg Points / User", f"{avg_pts:,.0f}")
        k4.metric("🎟️ Eligible (≥2K pts)", f"{pct_2k:.1f}%")
        k5.metric("🏅 Eligible (≥5K pts)", f"{pct_5k:.1f}%")
        k6.metric("🔗 K-Factor", f"{kf:.2f}", "viral coefficient")

        st.divider()

        # ── Prize Fairness Health Check (full width) ──────────
        st.subheader("📋 Prize Fairness Health Check")
        st.markdown(
            """
            <div style='display:flex;gap:12px;flex-wrap:wrap;
                        margin-bottom:8px;margin-top:2px'>
              <span style='font-size:.70rem;color:#64748B;
                           font-weight:600;align-self:center'>Key:</span>
              <span style='font-size:.70rem;color:#16A34A'>● Accessible</span>
              <span style='font-size:.70rem;color:#0284C7'>● Competitive</span>
              <span style='font-size:.70rem;color:#B45309'>● Oversubscribed</span>
              <span style='font-size:.70rem;color:#DC2626'>● Very few qualify</span>
              <span style='font-size:.68rem;color:#4A5568;align-self:center'>
                &nbsp;(users per seat: &lt;5 / 5–20 / &gt;20 / &lt;2% eligible)
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def _prize_card(row):
            n_elig  = int(row['n_eligible'])
            n_seats = int(row['n_winners'])
            pct     = row['eligible_pct']
            thresh  = int(row['threshold'])
            prize   = row['prize']
            ratio   = n_elig / max(n_seats, 1)
            if pct < 2:
                sc, sb, st_txt = "#DC2626", "#1F0A0A", "Very few qualify"
            elif ratio > 20:
                sc, sb, st_txt = "#B45309", "#1A120A", f"Oversubscribed {ratio:.0f}×"
            elif ratio > 5:
                sc, sb, st_txt = "#0284C7", "#0A1520", f"Competitive {ratio:.0f}×"
            else:
                sc, sb, st_txt = "#16A34A", "#0A1A0F", "Accessible"
            campaign = row['campaign_name'] if 'campaign_name' in row.index else None
            campaign_tag = ""
            if campaign:
                campaign_tag = (
                    f"<span style='background:#0F1724;border:1px solid #2D3F5C;"
                    f"color:#7DD3FC;border-radius:4px;padding:1px 7px;"
                    f"font-size:.60rem;font-weight:600;letter-spacing:.03em;"
                    f"white-space:nowrap'>{campaign}</span>"
                )
            return f"""
            <div style='display:grid;grid-template-columns:1fr auto;
                align-items:start;background:#131B28;
                border:1px solid #1E2D42;border-radius:6px;
                padding:8px 10px;margin-bottom:5px'>
              <div>
                <div style='display:flex;align-items:center;gap:6px;flex-wrap:wrap;
                            margin-bottom:2px'>
                  <div style='font-size:.80rem;font-weight:600;color:#CBD5E1'>{prize}</div>
                  {campaign_tag}
                </div>
                <div style='font-size:.68rem;color:#4A5568'>
                  <b style='color:#94A3B8'>{thresh:,} pts</b>
                  &nbsp;·&nbsp;{n_elig:,} ({pct:.1f}%) qualify
                  &nbsp;·&nbsp;{n_seats:,} seats
                </div>
              </div>
              <div style='background:{sb};border:1px solid {sc};
                color:{sc};border-radius:4px;padding:2px 7px;
                font-size:.63rem;font-weight:700;letter-spacing:.02em;
                white-space:nowrap;margin-left:6px;margin-top:2px'>
                {st_txt}
              </div>
            </div>"""

        display_df = raffle_df
        if 'campaign_name' in raffle_df.columns and raffle_df['campaign_name'].nunique() > 1:
            display_df = raffle_df.sort_values('campaign_name', kind='stable')
        rows       = list(display_df.iterrows())
        mid        = (len(rows) + 1) // 2
        left_html  = "".join(_prize_card(r) for _, r in rows[:mid])
        right_html = "".join(_prize_card(r) for _, r in rows[mid:])

        pc_left, pc_right = st.columns(2)
        with pc_left:
            st.markdown(left_html, unsafe_allow_html=True)
        with pc_right:
            st.markdown(right_html, unsafe_allow_html=True)

        st.divider()

        # ── User Growth Over 90 Days (full width) ─────────────
        st.subheader("📈 User Growth Over 90 Days")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=daily_df['day'], y=daily_df['cum_users'],
            mode='lines', name=scenario,
            line=dict(color='#2563EB', width=2),
            fill='tozeroy', fillcolor='rgba(37,99,235,0.07)',
        ))
        fig.add_hline(y=seed_users, line_dash='dot', line_color='#253347',
                      annotation_text="Seed Users", annotation_font_color='#4A5568')
        fig.update_layout(**PLOT_LAYOUT, height=260,
                          xaxis=dict(title="Day", **axis_style()),
                          yaxis=dict(title="Total Users", **axis_style()))
        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # Points distribution — redesigned as dual panel
        st.subheader("📊 Points Distribution — Can Users Reach Thresholds?")

        dist_col, elig_col = st.columns([1.4, 1])

        with dist_col:
            pts_arr = users_df['total_pts']
            pts_pos = pts_arr[pts_arr > 10]   # skip zero-pt inert users

            fig2 = go.Figure()
            fig2.add_trace(go.Histogram(
                x=pts_pos, nbinsx=70,
                marker_color='#6381ff', opacity=0.75,
                marker_line_width=0, name='Users',
            ))

            # Shaded bands between consecutive thresholds
            band_data = [
                (th_tshirt,     th_ask_crew,   'rgba(56,189,248,0.07)'),
                (th_ask_crew,   th_screening,  'rgba(52,211,153,0.07)'),
                (th_screening,  th_premiere,   'rgba(245,158,11,0.07)'),
                (th_premiere,   th_shoot,      'rgba(192,132,252,0.09)'),
            ]
            for x0, x1, fc in band_data:
                fig2.add_vrect(x0=x0, x1=x1, fillcolor=fc, line_width=0)

            # Threshold lines with label below the bar
            all_tlines = [
                (th_tshirt,     '#38bdf8', f'T-Shirt\n{th_tshirt:,}'),
                (th_ask_crew,   '#34d399', f'Ask Crew\n{th_ask_crew:,}'),
                (th_screening,  '#f59e0b', f'Screening\n{th_screening:,}'),
                (th_hoodie,     '#a78bfa', f'Hoodie\n{th_hoodie:,}'),
                (th_premiere,   '#fb7185', f'Premiere\n{th_premiere:,}'),
                (th_shoot,      '#c084fc', f'Shoot Spot\n{th_shoot:,}'),
            ]
            for tv, tc, tl in all_tlines:
                fig2.add_vline(x=tv, line_color=tc, line_dash='dot', line_width=1.8,
                               annotation_text=tl,
                               annotation_font=dict(color=tc, size=8),
                               annotation_position='top right')

            # Median reference line
            med = float(pts_pos.median())
            fig2.add_vline(x=med, line_color='rgba(255,255,255,0.4)',
                           line_dash='solid', line_width=1,
                           annotation_text=f'Median\n{med:,.0f}',
                           annotation_font=dict(color='#8a96b0', size=8),
                           annotation_position='top left')

            fig2.update_layout(
                **PLOT_LAYOUT, height=340,
                title='User Point Distribution (log scale — spreads the tail)',
                xaxis=dict(title='Total Points', type='log', tickformat=',d', **axis_style()),
                yaxis=dict(title='# Users', **axis_style()),
                bargap=0.02, showlegend=False,
            )
            st.plotly_chart(fig2, use_container_width=True)
            st.caption("⚠️ Log scale: each gridline is 10× the previous. Shaded zones = eligible tiers.")

        with elig_col:
            # Prize eligibility bar chart — directly answers 'can users reach these?'
            prize_rows = [
                (th_tshirt,     win_tshirt,    '\U0001f455 T-Shirt',         '#38bdf8'),
                (th_ask_crew,   win_ask_crew,  '\U0001f3a4 Ask the Crew',    '#34d399'),
                (th_hoodie,     win_hoodie,    '\U0001f9e5 Hoodie',          '#a78bfa'),
                (th_screening,  win_screening, '\U0001f3ac Priv. Screening', '#f59e0b'),
                (th_success,    win_success,   '\U0001f942 Success Party',   '#fbbf24'),
                (th_meet,       win_meet,      '\U0001f91d Meet & Greet',    '#fb7185'),
                (th_audio,      win_audio,     '\U0001f3a4 Audio Launch',    '#f472b6'),
                (th_premiere,   win_premiere,  '\U0001f3ad Premiere',        '#e879f9'),
                (th_signed_box, win_signed,    '\U0001f4e6 Signed Box',      '#c084fc'),
                (th_shoot,      win_shoot,     '\U0001f3ac Shoot Spot',      '#a855f7'),
            ]
            n_tot = len(users_df)
            p_names, p_elig, p_pct, p_cols, p_seats = [], [], [], [], []
            for thr, seats, lbl, col in prize_rows:
                n_e = int((users_df['total_pts'] >= thr).sum())
                p_names.append(lbl)
                p_elig.append(n_e)
                p_pct.append(n_e / n_tot * 100)
                p_cols.append(col)
                p_seats.append(seats)

            fig3 = go.Figure()
            fig3.add_trace(go.Bar(
                x=p_elig, y=p_names, orientation='h',
                marker_color=p_cols, marker_line_width=0,
                name='Eligible Users',
                text=[f"{n:,}  ({p:.1f}%)" for n, p in zip(p_elig, p_pct)],
                textposition='auto', textfont=dict(size=10),
            ))
            # Seats-available tick markers
            fig3.add_trace(go.Scatter(
                x=p_seats, y=p_names, mode='markers',
                marker=dict(symbol='line-ew-open', size=14,
                            color='rgba(255,255,255,0.7)',
                            line=dict(width=2.5, color='rgba(255,255,255,0.7)')),
                name='Seats available',
            ))
            fig3.update_layout(
                **PLOT_LAYOUT, height=340,
                title='Eligible Users vs Seats Available',
                xaxis=dict(title='# Users', **axis_style()),
                yaxis=dict(autorange='reversed', **axis_style()),
            )
            fig3.update_layout(legend=dict(orientation='h', y=-0.18, font_size=10))
            st.plotly_chart(fig3, use_container_width=True)
            st.caption("Bars = eligible pool. │ white tick = seats. Huge gap → very competitive.")

        # Scenario comparison (run on demand)
        st.subheader("⚖️ Scenario Comparison")
        compare_col, info_col = st.columns([1, 3])
        with compare_col:
            run_compare = st.button(
                "Compare 3 Scenarios",
                use_container_width=True,
            )
        with info_col:
            st.caption("Runs Pessimistic, Realistic, and Optimistic only when clicked.")

        if run_compare and run_scenarios_fn is not None:
            with st.spinner("📊 Comparing all 3 scenarios…"):
                scenario_results = run_scenarios_fn(**vars(cfg))
            st.session_state['scenario_results'] = scenario_results
            st.session_state['scenario_results_fingerprint'] = active_run_fingerprint

        if scenario_results:
            sc_cols = st.columns(3)
            colors  = {'Pessimistic': '#fb7185', 'Realistic': '#6381ff', 'Optimistic': '#10d9a0'}
            for i, (sc_name, sc_data) in enumerate(scenario_results.items()):
                with sc_cols[i]:
                    sc_n    = sc_data['n_total']
                    sc_k    = sc_data['k_factor']
                    sc_avg  = sc_data['users_df']['total_pts'].mean()
                    sc_fair = sc_data['fairness']['avg_fairness_score']
                    st.markdown(
                        f"<div style='background:rgba(99,129,255,.06);border-radius:10px;"
                        f"padding:16px;border-top:3px solid {colors[sc_name]}'>"
                        f"<div style='font-size:.7rem;font-weight:700;text-transform:uppercase;"
                        f"color:{colors[sc_name]};margin-bottom:10px'>{sc_name}</div>"
                        f"<div style='font-size:1.6rem;font-weight:800'>{fmt_n(sc_n)}</div>"
                        f"<div style='font-size:.72rem;color:#8a96b0'>total users</div>"
                        f"<div style='margin-top:10px;font-size:.82rem'>K-factor: <b>{sc_k}</b></div>"
                        f"<div style='font-size:.82rem'>Avg pts: <b>{sc_avg:,.0f}</b></div>"
                        f"<div style='font-size:.82rem'>Fairness: <b>{sc_fair}/100</b></div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
