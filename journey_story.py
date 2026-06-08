"""
journey_story.py
Builds and renders personalised narrative user journeys from simulation data.
"""
import streamlit as st
import plotly.graph_objects as go
import pandas as pd
import numpy as np

TIER_NAMES  = {0: None,    1: 'Silver', 2: 'Gold',   3: 'Platinum'}
TIER_ICONS  = {0: '',      1: '🥈',     2: '🥇',     3: '💎'}
TIER_COLORS = {1: '#b0b8c1', 2: '#f59e0b', 3: '#c084fc'}
TIER_COSTS  = {1: 2_500,     2: 4_000,     3: 5_000}


# ─────────────────────────────────────────────────────────────
# 1.  BUILD STORY FROM SIMULATION DATA
# ─────────────────────────────────────────────────────────────
def build_user_story(user_id: int, users_df, events_df, referrer_series, campaign_defs=None) -> list:
    """
    Convert a user's daily events rows into a chronological list of
    narrative event dicts ready for rendering.
    """
    uid  = int(user_id)
    user = users_df.iloc[uid]

    user_evs = (
        events_df[events_df['user_id'] == uid]
        .sort_values('day')
        .reset_index(drop=True)
    )

    story    = []
    prev_tier = 0

    def _campaign_context(row, day):
        campaign_name = row.get('campaign_name', '')
        campaign_name = str(campaign_name) if pd.notna(campaign_name) else ''
        campaign_day = int(row.get('campaign_day', 0) or 0)
        if campaign_name:
            return campaign_name, campaign_day
        if not campaign_defs:
            return '', 0
        zero_based_day = day - 1
        candidates = [
            campaign for campaign in campaign_defs
            if campaign.start_day <= zero_based_day < campaign.start_day + campaign.duration_days
        ]
        if campaign_day > 0:
            candidates = [
                campaign for campaign in candidates
                if zero_based_day - campaign.start_day + 1 == campaign_day
            ]
        if len(candidates) == 1:
            campaign = candidates[0]
            return campaign.movie_name, zero_based_day - campaign.start_day + 1
        return '', campaign_day

    # ── Pre-build: day → [referee user_ids] ──────────────────
    # referrer_series: index=user_id, value=referrer_id
    referrer_vals = referrer_series.values          # array of referrer_id per user
    day_to_refs   = {}                               # {join_day: [user_ids]}
    for ruid, ref_val in enumerate(referrer_vals):
        if pd.notna(ref_val) and int(ref_val) == uid:
            rjoin = int(users_df.iloc[ruid]['join_day'])
            day_to_refs.setdefault(rjoin, []).append(ruid)
    total_referred = sum(len(v) for v in day_to_refs.values())

    # ── Opening card ─────────────────────────────────────────
    join_day = int(user['join_day'])
    if join_day == 0:
        story.append(dict(
            day=0, icon='📲',
            action='App Installed — Original Seed User',
            detail=(
                f'Segment: {user["segment"]} · Persona: {user["persona"]}'
                + (f' · Referred {total_referred} users total' if total_referred else '')
            ),
            pts=0, color='#6381ff', cum=0,
        ))
    else:
        ref_val = referrer_series.iloc[uid]
        ref_txt = (f'Referred by User #{int(ref_val)}'
                   if pd.notna(ref_val) else 'Referred install')
        story.append(dict(
            day=join_day, icon='📲',
            action='App Installed via Friend\'s Referral',
            detail=(
                f'{ref_txt} · Segment: {user["segment"]}'
                + (f' · Referred {total_referred} users total' if total_referred else '')
            ),
            pts=200, color='#6381ff', cum=200,
        ))

    fallback_cum = story[0]['cum'] if story else 0

    # ── Daily event rows ─────────────────────────────────────
    for _, row in user_evs.iterrows():
        day    = int(row['day'])
        streak = int(row['streak_count'])
        cum    = float(row['cum_pts'])     # end-of-day total (after tier burn)
        campaign_name, campaign_day = _campaign_context(row, day)
        campaign_ctx = (
            f'{campaign_name} · Campaign Day {campaign_day}'
            if campaign_name and campaign_day > 0
            else campaign_name
        )

        evs_today = []   # collect this day's events in order

        # Login
        if row['did_login'] and row['pts_login'] > 0:
            streak_hint = (
                f'{streak}/7 toward streak bonus' if 0 < streak < 7
                else f'Streak: {streak} days!'
            )
            evs_today.append(dict(
                icon='☀️', action=f'Daily Login · Day {day}',
                detail=streak_hint,
                pts=int(row['pts_login']), color='#6381ff',
            ))

        # Push notification (one-time)
        if row['pts_push'] > 0:
            evs_today.append(dict(
                icon='🔔', action='Enabled Push Notifications',
                detail='One-time action · permanently locked in',
                pts=int(row['pts_push']), color='#38bdf8',
            ))

        # Daily quiz (login required)
        if row.get('pts_quiz', 0) > 0:
            pts_q = int(row['pts_quiz'])
            evs_today.append(dict(
                icon='🧠',
                action='Daily Quiz',
                detail=f'Correct answers · +{pts_q:,} pts',
                pts=pts_q,
                color='#818cf8',
            ))

        # Trailer
        if row['pts_trailer'] > 0:
            evs_today.append(dict(
                icon='🎬',
                action=f'Watched Full Trailer{f" — {campaign_name}" if campaign_name else ""}',
                detail=f'{campaign_ctx} · 3-min theatrical trailer' if campaign_ctx else '3-min theatrical trailer',
                pts=int(row['pts_trailer']), color='#10d9a0',
            ))

        # Teaser
        if row['pts_teaser'] > 0:
            evs_today.append(dict(
                icon='▶️',
                action=f'Watched Teaser Clip{f" — {campaign_name}" if campaign_name else ""}',
                detail=f'{campaign_ctx} · Short teaser — separate reward from trailer' if campaign_ctx else 'Short teaser — separate reward from trailer',
                pts=int(row['pts_teaser']), color='#34d399',
            ))

        # Promo
        if row.get('pts_promo', 0) > 0:
            evs_today.append(dict(
                icon='🎞️',
                action=f'Watched Promo{f" — {campaign_name}" if campaign_name else ""}',
                detail=f'{campaign_ctx} · Campaign promo content' if campaign_ctx else 'Campaign promo content',
                pts=int(row['pts_promo']), color='#2dd4bf',
            ))

        # Share
        if row['pts_share'] > 0:
            n_sh = max(1, round(float(row['pts_share']) / 30))
            evs_today.append(dict(
                icon='📤',
                action=f'Shared Content {f"({n_sh}x)" if n_sh > 1 else ""}',
                detail='Tracking link auto-embedded · earns click pts too',
                pts=int(row['pts_share']), color='#f59e0b',
            ))

        # Clicks on shared links
        if row['pts_clicks'] > 0:
            n_cl = min(100, max(1, round(float(row['pts_clicks']) / 34.25)))
            evs_today.append(dict(
                icon='👆',
                action=f'~{n_cl:,} Click{"s" if n_cl > 1 else ""} on Your Shared Link',
                detail=f'+{int(row["pts_clicks"]):,} pts from link engagement',
                pts=int(row['pts_clicks']), color='#f472b6',
            ))

        # Optional social UGC post
        if row.get('pts_ugc', 0) > 0:
            evs_today.append(dict(
                icon='📱',
                action=f'Verified Social UGC Post{f" — {campaign_name}" if campaign_name else ""}',
                detail=(
                    f'{campaign_ctx} · Verified Instagram / YouTube Shorts / Facebook / X / Reddit / ShareChat post'
                    if campaign_ctx else
                    'Verified Instagram / YouTube Shorts / Facebook / X / Reddit / ShareChat post'
                ),
                pts=int(row['pts_ugc']), color='#38bdf8',
            ))

        # Streak milestone bonus
        if row['pts_streak'] > 0:
            if streak >= 30:
                si, sl = '🌟', f'{streak}-Day Streak LEGENDARY Bonus!'
            elif streak >= 15:
                si, sl = '⚡', f'{streak}-Day Streak MEGA Bonus!'
            else:
                si, sl = '🔥', f'{streak}-Day Streak Bonus!'
            evs_today.append(dict(
                icon=si, action=sl,
                detail=f'+{int(row["pts_streak"]):,} pts milestone reward',
                pts=int(row['pts_streak']), color='#c084fc',
            ))

        # Referral installs earned today
        if row['pts_ref'] > 0:
            n_r = max(1, round(float(row['pts_ref']) / 200))
            # Which specific user IDs joined via this user today? With quality-gated
            # referrals, the payout can happen later when the friend completes a task.
            refs_today = day_to_refs.get(day, [])
            if refs_today:
                shown = refs_today[:8]
                ids_str = ', '.join(f'#{r}' for r in shown)
                if len(refs_today) > 8:
                    ids_str += f' +{len(refs_today) - 8} more'
                ref_detail = f'{n_r} × 200 pts  ·  Referred: {ids_str}'
                ref_action = f'{n_r} Friend{"s" if n_r > 1 else ""} Installed via Your Referral'
            else:
                ref_detail = f'{n_r} × 200 pts · referred friend completed a campaign task'
                ref_action = f'{n_r} Referral Quality Bonus{"es" if n_r > 1 else ""} Unlocked'
            evs_today.append(dict(
                icon='🎉',
                action=ref_action,
                detail=ref_detail,
                pts=int(row['pts_ref']), color='#fb7185',
            ))

        # Invite task completion
        if row.get('pts_invite_task', 0) > 0:
            evs_today.append(dict(
                icon='🏁',
                action=f'Movie Invite Task Completed{f" — {campaign_name}" if campaign_name else ""}',
                detail=f'{campaign_ctx} · Invited enough friends for this campaign' if campaign_ctx else 'Invited enough friends for this campaign',
                pts=int(row['pts_invite_task']), color='#22c55e',
            ))

        # Tier upgrade (detect by pts_burned_day > 0 + tier_after)
        tier_now = int(row.get('tier_after', 0))
        if tier_now > prev_tier:
            for t in range(prev_tier + 1, tier_now + 1):
                evs_today.append(dict(
                    icon=TIER_ICONS[t],
                    action=f'Burned {TIER_COSTS[t]:,} pts → {TIER_NAMES[t]} Tier Unlocked!',
                    detail='Permanent badge · exclusive event access',
                    pts=-TIER_COSTS[t],
                    color=TIER_COLORS[t],
                ))
            prev_tier = tier_now

        day_visible_pts = sum(float(ev['pts']) for ev in evs_today)
        fallback_cum += day_visible_pts
        if cum <= 0 and fallback_cum > 0:
            cum = fallback_cum
        elif cum > 0:
            fallback_cum = cum

        # Set cum on last event of the day, None on others
        for i, ev in enumerate(evs_today):
            ev['day'] = day
            ev['cum'] = cum if i == len(evs_today) - 1 else None
            story.append(ev)

    # ── Fill in intermediate cums ─────────────────────────────
    running = story[0]['cum'] if story else 0
    for ev in story:
        if ev['cum'] is None:
            ev['cum'] = running
        else:
            running = ev['cum']

    return story


# ─────────────────────────────────────────────────────────────
# 2.  RENDER THE STORY
# ─────────────────────────────────────────────────────────────
def _day_label(day: int, join_day: int) -> str:
    if day == 0:
        return 'Day 0 — Install'
    if day == join_day and join_day > 0:
        return f'Day {day} — Referral Install'
    return f'Day {day}'


def render_user_story(user_id: int, users_df, events_df,
                      referrer_series, PLOT_LAYOUT, axis_style,
                      campaign_defs=None):
    """Build + render a personalised journey for user_id."""

    story = build_user_story(user_id, users_df, events_df, referrer_series, campaign_defs)

    if not story:
        st.info(f'User #{user_id} is dormant — no active days recorded.')
        return

    user      = users_df.iloc[int(user_id)]
    join_day  = int(user['join_day'])
    n_days    = len(events_df[events_df['user_id'] == int(user_id)])
    final_pts = float(user['total_pts'])
    tier      = int(user['tier'])

    # ── Profile banner ────────────────────────────────────────
    seg_color_map = {
        'Super Fan': '#f59e0b', 'Engaged': '#10b981',
        'Casual': '#6366f1',   'Passive': '#94a3b8', 'Dormant': '#475569',
    }
    seg_col = seg_color_map.get(user['segment'], '#6381ff')
    tier_badge = (f"&nbsp;<span style='background:{TIER_COLORS.get(tier,'#555')};color:#fff;"
                  f"border-radius:20px;padding:2px 9px;font-size:.7rem'>"
                  f"{TIER_ICONS[tier]} {TIER_NAMES[tier]}</span>"
                  if tier > 0 else '')
    gamer_badge = ("&nbsp;<span style='background:rgba(251,113,133,.15);color:#fb7185;"
                   "border-radius:20px;padding:2px 9px;font-size:.7rem'>🎮 Gamer</span>"
                   if user['is_gamer'] else '')
    join_txt = ('Seed User' if join_day == 0
                else f'Joined Day {join_day} · Gen {int(user["generation"])}')

    st.markdown(
        f"<div style='background:rgba(99,129,255,.07);border-radius:12px;"
        f"padding:14px 20px;border-left:4px solid {seg_col};margin-bottom:14px'>"
        f"<div style='font-size:1.15rem;font-weight:800;color:#e8edf5'>"
        f"User #{user_id}{tier_badge}{gamer_badge}</div>"
        f"<div style='font-size:.8rem;color:#8a96b0;margin-top:5px'>"
        f"{join_txt} &nbsp;·&nbsp; Segment: <b>{user['segment']}</b> &nbsp;·&nbsp; "
        f"Persona: <b>{user['persona']}</b> &nbsp;·&nbsp; "
        f"Active days: <b>{n_days}</b> &nbsp;·&nbsp; "
        f"Final pts: <b style='color:#6381ff'>{final_pts:,.0f}</b></div></div>",
        unsafe_allow_html=True,
    )

    # ── Two-column layout ─────────────────────────────────────
    left, right = st.columns([1.05, 1])

    with left:
        _render_html_timeline(story, join_day)

    with right:
        _render_story_chart(story, user_id, PLOT_LAYOUT, axis_style)


def _render_html_timeline(story: list, join_day: int):
    """Render the HTML event card feed."""
    parts = ["<div style='font-family:Inter,sans-serif;padding-right:6px'>"]
    current_day = None

    for ev in story:
        day = ev['day']
        if day != current_day:
            current_day = day
            dlbl = _day_label(day, join_day)
            parts.append(
                f"<div style='display:flex;align-items:center;margin:14px 0 7px'>"
                f"<div style='height:1px;flex:1;background:rgba(99,129,255,0.15)'></div>"
                f"<div style='margin:0 9px;font-size:.68rem;font-weight:700;color:#6381ff;"
                f"background:rgba(99,129,255,0.12);border-radius:20px;padding:2px 10px;"
                f"white-space:nowrap'>{dlbl}</div>"
                f"<div style='height:1px;flex:1;background:rgba(99,129,255,0.15)'></div>"
                f"</div>"
            )

        is_zero = ev['pts'] == 0
        is_burn = ev['pts'] < 0
        pts_col = '#8a96b0' if is_zero else ('#fb7185' if is_burn else ev['color'])
        pts_txt = ('—' if is_zero
                   else f"-{abs(ev['pts']):,} pts 🔥" if is_burn
                   else f"+{ev['pts']:,} pts")
        cum_txt = ('' if is_zero
                   else f"Running: {ev['cum']:,.0f} pts")
        bg      = 'rgba(71,85,105,0.05)' if is_zero else 'rgba(99,129,255,0.06)'
        border  = 'rgba(71,85,105,0.25)' if is_zero else ev['color']
        fade    = 'opacity:0.45;' if is_zero else ''

        parts.append(
            f"<div style='display:flex;align-items:flex-start;margin-bottom:5px;{fade}'>"
            f"<div style='flex-shrink:0;width:24px;text-align:center;padding-top:9px'>"
            f"<div style='width:7px;height:7px;border-radius:50%;background:{border};"
            f"margin:0 auto'></div></div>"
            f"<div style='flex:1;background:{bg};border-radius:8px;padding:7px 11px;"
            f"border-left:3px solid {border}'>"
            f"<div style='display:flex;justify-content:space-between;align-items:center'>"
            f"<div style='font-size:.83rem;font-weight:600;color:#e8edf5'>"
            f"{ev['icon']} &nbsp;{ev['action']}</div>"
            f"<div style='text-align:right;flex-shrink:0;margin-left:8px'>"
            f"<div style='font-weight:700;color:{pts_col};font-size:.83rem'>{pts_txt}</div>"
            f"<div style='font-size:.63rem;color:#6381ff'>{cum_txt}</div>"
            f"</div></div>"
            + (f"<div style='font-size:.7rem;color:#8a96b0;margin-top:1px'>{ev['detail']}</div>"
               if ev.get('detail') else '')
            + "</div></div>"
        )

    parts.append("</div>")
    st.markdown("\n".join(parts), unsafe_allow_html=True)


def _render_story_chart(story: list, user_id: int, PLOT_LAYOUT, axis_style):
    """Render the cumulative points growth chart."""
    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)

    # Only plot points-earning events
    chart = [e for e in story if e['pts'] != 0]
    if not chart:
        return

    xs   = [e['day']   for e in chart]
    ys   = [e['cum']   for e in chart]
    cols = [e['color'] for e in chart]
    acts = [e['action'] for e in chart]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode='none', fill='tozeroy',
        fillcolor='rgba(99,129,255,0.07)', showlegend=False,
    ))
    fig.add_trace(go.Scatter(
        x=xs, y=ys, mode='lines+markers',
        line=dict(color='#6381ff', width=2.5),
        marker=dict(size=10, color=cols,
                    line=dict(width=2, color='#0f1629')),
        text=acts,
        hovertemplate='<b>%{text}</b><br>Day %{x}<br>Total: %{y:,} pts<extra></extra>',
        showlegend=False,
    ))

    # Annotate milestone / special events
    for ev in chart:
        if ev['icon'] in ('🔥', '⚡', '🌟', '🥈', '🥇', '💎', '🎉'):
            fig.add_annotation(
                x=ev['day'], y=ev['cum'],
                text=ev['icon'], showarrow=False,
                yshift=16, font=dict(size=13),
            )

    base = {k: v for k, v in PLOT_LAYOUT.items() if k not in ('margin', 'legend')}
    fig.update_layout(
        **base, height=480,
        title=f'User #{user_id} — Cumulative Points',
        xaxis=dict(title='Day', **axis_style()),
        yaxis=dict(title='Total Points', **axis_style()),
    )
    fig.update_layout(margin=dict(l=8, r=8, t=40, b=8))
    st.plotly_chart(fig, use_container_width=True)

    # Quick stats
    max_day = max((e['day'] for e in chart), default=0)
    max_cum = max((e['cum'] for e in chart), default=0)
    n_referrals = sum(1 for e in chart if e['icon'] == '🎉')
    k1, k2, k3 = st.columns(3)
    k1.metric('Peak Points', f'{max_cum:,.0f}')
    k2.metric('Active Until', f'Day {max_day}')
    k3.metric('Referral Events', str(n_referrals))
