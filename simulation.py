"""
simulation.py
Movie Campaign Simulation Engine — Vectorized NumPy implementation
Supports 10K seed users, referral chains, streak tracking,
Stake-and-Win raffle mechanics, and leaderboard snapshots.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Any

# ── Constants ────────────────────────────────────────────────
SEG_NAMES       = ['Super Fan', 'Engaged', 'Casual', 'Passive', 'Dormant']
SEG_COLORS      = ['#f59e0b', '#10b981', '#6366f1', '#94a3b8', '#475569']
SEG_SHARES      = np.array([0.08, 0.22, 0.40, 0.20, 0.10])
SEG_MULTIPLIERS = np.array([2.5,   1.6,  0.9,   0.4,  0.1])

PERSONA_NAMES  = ['Casual Sharer', 'Active Sharer', 'Influencer']
PERSONA_COLORS = ['#38bdf8', '#a78bfa', '#f59e0b']
PERSONA_SHARES = np.array([0.60, 0.30, 0.10])
PERSONA_RANGES = [(5, 20), (20, 100), (100, 500)]

PRIZES = [
    {'id': 'shooting_spot',     'label': '🎬 Shooting Spot Visit',        'tier': 'platinum'},
    {'id': 'audio_launch',      'label': '🎤 Audio Launch',                'tier': 'gold'},
    {'id': 'meet_greet',        'label': '🤝 Meet & Greet with Actors',    'tier': 'gold'},
    {'id': 'premiere',          'label': '🎭 Exclusive Premiere Show',     'tier': 'gold'},
    {'id': 'private_screening', 'label': '🎬 Private Screening',           'tier': 'silver'},
    {'id': 'success_party',     'label': '🥂 Success Party',               'tier': 'silver'},
    {'id': 'ask_crew',          'label': '🎙️ Ask the Crew',                'tier': 'bronze'},
    {'id': 'tshirt',            'label': '👕 T-Shirt (Round 1 · Day 30)',  'tier': 'bronze', 'day': 30},
    {'id': 'hoodie',            'label': '🧥 Hoodie (Round 2 · Day 60)',   'tier': 'silver', 'day': 60},
    {'id': 'signed_box',        'label': '📦 Signed Merch Box (R3 · Day 90)', 'tier': 'platinum', 'day': 90},
]

# ── Scenario parameters (each dimension controlled independently) ─
@dataclass
class ScenarioParams:
    """
    What changes between Pessimistic / Realistic / Optimistic:
      - login_mult:    daily login probability multiplier
      - ref_mult:      referral conversion rate multiplier
      - content_mult:  trailer/teaser watch probability multiplier
      - share_mult:    share rate multiplier
      - click_mult:    clicks-per-share multiplier (persona ranges scaled)
      - tier_rate_mult:tier upgrade adoption multiplier
      - seg_shares:    audience segment mix (more/less engaged users)
    """
    login_mult:    float
    ref_mult:      float
    content_mult:  float
    share_mult:    float
    click_mult:    float
    tier_rate_mult:float
    seg_shares:    np.ndarray   # shape (5,) sums to 1.0

SCENARIO_PARAMS = {
    'Pessimistic': ScenarioParams(
        login_mult=0.60,    # 40% fewer daily logins
        ref_mult=0.40,      # 60% fewer successful referral conversions
        content_mult=0.50,  # half as many trailer/teaser watches
        share_mult=0.50,    # half as many shares
        click_mult=0.60,    # fewer clicks per share
        tier_rate_mult=0.60,# users slower to burn for tier
        # Audience skews Passive/Dormant — app is less talked-about
        seg_shares=np.array([0.04, 0.13, 0.35, 0.30, 0.18]),
    ),
    'Realistic': ScenarioParams(
        login_mult=1.00,
        ref_mult=1.00,
        content_mult=1.00,
        share_mult=1.00,
        click_mult=1.00,
        tier_rate_mult=1.00,
        seg_shares=np.array([0.08, 0.22, 0.40, 0.20, 0.10]),
    ),
    'Optimistic': ScenarioParams(
        login_mult=1.30,    # 30% more daily logins (buzz is high)
        ref_mult=1.50,      # 50% better referral conversion
        content_mult=1.40,  # trailer/teaser consumption is up
        share_mult=1.60,    # users share much more
        click_mult=1.50,    # each share gets more clicks
        tier_rate_mult=1.30,# users eager to upgrade tiers
        # Audience skews Super Fan/Engaged — film has strong fanbase
        seg_shares=np.array([0.15, 0.32, 0.35, 0.13, 0.05]),
    ),
}

# Keep legacy name for the comparison helper
SCENARIO_MULTS = {'Pessimistic': 0.5, 'Realistic': 1.0, 'Optimistic': 1.8}
TIER_COLORS    = {'bronze': '#cd7f32', 'silver': '#b0b8c1', 'gold': '#f59e0b', 'platinum': '#c084fc'}


# ── Configuration dataclass ──────────────────────────────────
@dataclass
class SimConfig:
    # Campaign
    seed_users:    int   = 10_000
    campaign_days: int   = 90
    random_seed:   int   = 42
    scenario:      str   = 'Realistic'

    # Action points
    pts_push_notif:    int = 50
    pts_daily_login:   int = 100
    pts_watch_trailer: int = 250
    pts_watch_teaser:  int = 250
    pts_share_content: int = 30
    pts_referral_each: int = 200

    # Streak bonuses
    pts_streak_7:  int = 500
    pts_streak_15: int = 1_500
    pts_streak_30: int = 5_000

    # Click points per content type (per click on tracking link)
    pts_click_trailer: int = 50
    pts_click_teaser:  int = 30
    pts_click_poster:  int = 15
    pts_click_promo:   int = 20

    # Referral
    referral_conv_rate: float = 0.50

    # Prize thresholds
    thresh_shooting_spot:     int = 8_000
    thresh_audio_launch:      int = 5_000
    thresh_meet_greet:        int = 4_000
    thresh_premiere:          int = 6_000
    thresh_private_screening: int = 3_000
    thresh_success_party:     int = 3_000
    thresh_ask_crew:          int = 2_000
    thresh_tshirt:            int = 1_000
    thresh_hoodie:            int = 3_000
    thresh_signed_box:        int = 6_000

    # Prize winner counts
    win_shooting_spot:     int = 10
    win_audio_launch:      int = 50
    win_meet_greet:        int = 200
    win_premiere:          int = 50
    win_private_screening: int = 100
    win_success_party:     int = 50
    win_ask_crew:          int = 200
    win_tshirt:            int = 1_000
    win_hoodie:            int = 500
    win_signed_box:        int = 100

    # Gamer / abuse settings
    gamer_pct:              float = 0.02
    gamer_click_multiplier: float = 10.0

    # Loyalty tier system (burn points to upgrade tier)
    tier_silver_cost:   int   = 2_500
    tier_gold_cost:     int   = 4_000
    tier_platinum_cost: int   = 5_000
    tier_upgrade_rate:  float = 0.50

    # Optional override — set from UI sliders to bypass hardcoded scenario defaults
    scenario_params_override: object = None  # ScenarioParams | None

    @property
    def scenario_mult(self) -> float:
        return SCENARIO_MULTS.get(self.scenario, 1.0)

    @property
    def scenario_params(self) -> 'ScenarioParams':
        if self.scenario_params_override is not None:
            return self.scenario_params_override
        return SCENARIO_PARAMS.get(self.scenario, SCENARIO_PARAMS['Realistic'])

    def prize_thresholds(self) -> Dict[str, int]:
        return {
            'shooting_spot':     self.thresh_shooting_spot,
            'audio_launch':      self.thresh_audio_launch,
            'meet_greet':        self.thresh_meet_greet,
            'premiere':          self.thresh_premiere,
            'private_screening': self.thresh_private_screening,
            'success_party':     self.thresh_success_party,
            'ask_crew':          self.thresh_ask_crew,
            'tshirt':            self.thresh_tshirt,
            'hoodie':            self.thresh_hoodie,
            'signed_box':        self.thresh_signed_box,
        }

    def prize_winners(self) -> Dict[str, int]:
        return {
            'shooting_spot':     self.win_shooting_spot,
            'audio_launch':      self.win_audio_launch,
            'meet_greet':        self.win_meet_greet,
            'premiere':          self.win_premiere,
            'private_screening': self.win_private_screening,
            'success_party':     self.win_success_party,
            'ask_crew':          self.win_ask_crew,
            'tshirt':            self.win_tshirt,
            'hoodie':            self.win_hoodie,
            'signed_box':        self.win_signed_box,
        }


# ── Helper: Gini coefficient ─────────────────────────────────
def gini_coefficient(arr: np.ndarray) -> float:
    arr = arr[arr > 0].astype(np.float64)
    if len(arr) < 2:
        return 0.0
    arr = np.sort(arr)
    n   = len(arr)
    s   = arr.sum()
    if s == 0:
        return 0.0
    return float((2.0 * np.dot(np.arange(1, n + 1), arr)) / (n * s) - (n + 1) / n)


# ── Helper: Lorenz curve points ──────────────────────────────
def lorenz_curve(arr: np.ndarray):
    arr = np.sort(arr[arr > 0].astype(float))
    if len(arr) == 0:
        return np.array([0, 1]), np.array([0, 1])
    cum    = np.cumsum(arr)
    x_vals = np.concatenate([[0], np.arange(1, len(arr)+1) / len(arr)])
    y_vals = np.concatenate([[0], cum / cum[-1]])
    return x_vals, y_vals


# ── Main simulation ──────────────────────────────────────────
def simulate(config: SimConfig):
    rng = np.random.default_rng(config.random_seed)
    sp  = config.scenario_params
    D   = config.campaign_days
    N0  = config.seed_users

    # Pre-allocate arrays (up to 8× seed users for referral growth)
    MAX = N0 * 8
    N   = N0   # current live user count

    # ── User attribute arrays ─────────────────────────────────
    seg_a     = np.full(MAX, -1,    dtype=np.int8)
    persona_a = np.full(MAX, -1,    dtype=np.int8)
    gamer_a   = np.zeros(MAX,       dtype=bool)
    join_a    = np.full(MAX, 9999,  dtype=np.int16)
    gen_a     = np.full(MAX, -1,    dtype=np.int8)
    mult_a    = np.zeros(MAX,       dtype=np.float32)

    seg_a[:N]     = rng.choice(len(sp.seg_shares), N, p=sp.seg_shares)
    persona_a[:N] = rng.choice(len(PERSONA_SHARES), N, p=PERSONA_SHARES)
    gamer_a[:N]   = rng.random(N) < config.gamer_pct
    join_a[:N]    = 0
    gen_a[:N]     = 0
    mult_a[:N]    = SEG_MULTIPLIERS[seg_a[:N]]

    # Referrer tracking (-1 = seed user, no referrer)
    referrer_a = np.full(MAX, -1, dtype=np.int32)

    # ── Points arrays ─────────────────────────────────────────
    total_pts = np.zeros(MAX, dtype=np.float32)
    week_pts  = np.zeros(MAX, dtype=np.float32)
    month_pts = np.zeros(MAX, dtype=np.float32)

    # Action-level point tracking (for analytics tab)
    pts_login_a   = np.zeros(MAX, dtype=np.float32)
    pts_streak_a  = np.zeros(MAX, dtype=np.float32)
    pts_push_a    = np.zeros(MAX, dtype=np.float32)
    pts_trailer_a = np.zeros(MAX, dtype=np.float32)
    pts_teaser_a  = np.zeros(MAX, dtype=np.float32)
    pts_share_a   = np.zeros(MAX, dtype=np.float32)
    pts_clicks_a  = np.zeros(MAX, dtype=np.float32)
    pts_ref_a     = np.zeros(MAX, dtype=np.float32)

    # Per-day event capture (columnar lists for fast DataFrame build)
    ev_user   = []
    ev_day    = []
    ev_login  = []
    ev_streak = []
    ev_pl     = []   # pts_login
    ev_ps     = []   # pts_streak
    ev_pp     = []   # pts_push
    ev_ptr    = []   # pts_trailer
    ev_pts_ts = []   # pts_teaser
    ev_psh    = []   # pts_share
    ev_pck    = []   # pts_clicks
    ev_prf    = []   # pts_ref
    ev_tot    = []   # pts_day_total
    ev_cum    = []   # cumulative pts as of end of day

    # ── Tier system arrays ────────────────────────────────────
    # 0=None, 1=Silver, 2=Gold, 3=Platinum
    tier_a            = np.zeros(MAX, dtype=np.int8)
    pts_burned_tier_a = np.zeros(MAX, dtype=np.float32)
    ev_tier_after     = []   # tier level AFTER today (for events)
    ev_pts_burned_day = []   # pts burned for tier upgrade today

    # ── Behaviour tracking ────────────────────────────────────
    streak_a   = np.zeros(MAX, dtype=np.int16)
    prev_login = np.zeros(MAX, dtype=bool)
    push_done  = np.zeros(MAX, dtype=bool)

    # ── Weighted avg pts per click (across content types) ─────
    click_wts      = np.array([0.40, 0.30, 0.15, 0.15])
    click_vals     = np.array([config.pts_click_trailer, config.pts_click_teaser,
                               config.pts_click_poster,  config.pts_click_promo],
                              dtype=np.float32)
    avg_click_pts  = float((click_wts * click_vals).sum())

    # ── Output collectors ─────────────────────────────────────
    daily_records = []
    weekly_lb     = []
    monthly_lb    = []
    total_referrals = 0

    # ── Day loop ──────────────────────────────────────────────
    for day in range(D):
        active_mask = join_a[:N] <= day
        idx         = np.where(active_mask)[0]
        n_a         = len(idx)

        if n_a == 0:
            daily_records.append({
                'day': day + 1, 'new_users': 0,
                'total_users': N, 'pts_awarded': 0.0, 'n_active': 0,
            })
            continue

        m       = mult_a[idx].astype(np.float64)
        day_pts = np.zeros(n_a, dtype=np.float64)

        # 1. Daily login — scaled by scenario login_mult
        login_p = np.clip(0.65 * m / 2.5 * sp.login_mult, 0.03, 0.95)
        logged  = rng.random(n_a) < login_p
        dp_login = logged.astype(np.float64) * config.pts_daily_login
        day_pts += dp_login
        pts_login_a[idx] += dp_login

        # 2. Streak tracking + bonuses
        old_s   = streak_a[idx].astype(np.int32)
        old_prv = prev_login[idx]
        new_s   = np.where(logged, np.where(old_prv, old_s + 1, 1), 0)
        streak_a[idx]   = new_s.astype(np.int16)
        prev_login[idx] = logged

        bonus = np.zeros(n_a, dtype=np.float64)
        bonus += ((new_s % 7  == 0) & (new_s > 0) & logged) * config.pts_streak_7
        bonus += ((new_s % 15 == 0) & (new_s > 0) & logged) * config.pts_streak_15
        bonus += ((new_s % 30 == 0) & (new_s > 0) & logged) * config.pts_streak_30
        day_pts += bonus
        pts_streak_a[idx] += bonus

        # 3. Push notification (one-time, probability tapers after done)
        not_done = ~push_done[idx]
        push_p   = np.clip(0.55 * m / 2.5 * 0.12, 0.0, 0.15)
        did_push = not_done & (rng.random(n_a) < push_p)
        dp_push  = did_push.astype(np.float64) * config.pts_push_notif
        day_pts += dp_push
        push_done[idx]  |= did_push
        pts_push_a[idx] += dp_push

        # 4. Watch full trailer — scaled by scenario content_mult
        tr_p      = np.clip(0.40 * m / 2.5 * 5.0 / D * sp.content_mult, 0.0, 0.18)
        did_tr    = rng.random(n_a) < tr_p
        dp_tr     = did_tr.astype(np.float64) * config.pts_watch_trailer
        day_pts  += dp_tr
        pts_trailer_a[idx] += dp_tr

        # 5. Watch teaser — scaled by scenario content_mult
        ts_p      = np.clip(0.45 * m / 2.5 * 5.0 / D * sp.content_mult, 0.0, 0.20)
        did_ts    = rng.random(n_a) < ts_p
        dp_ts     = did_ts.astype(np.float64) * config.pts_watch_teaser
        day_pts  += dp_ts
        pts_teaser_a[idx] += dp_ts

        # 6. Share content — scaled by scenario share_mult
        sh_p      = np.clip(0.22 * m / 2.5 * 4.0 / D * sp.share_mult, 0.0, 0.12)
        did_share = rng.random(n_a) < sh_p
        dp_sh     = did_share.astype(np.float64) * config.pts_share_content
        day_pts  += dp_sh
        pts_share_a[idx] += dp_sh

        # 7. Clicks received on shared tracking links
        click_pts_day = np.zeros(n_a, dtype=np.float64)
        if did_share.any():
            per = persona_a[idx]
            gam = gamer_a[idx]
            clicks = np.zeros(n_a, dtype=np.float64)

            for pid, (cmin, cmax) in enumerate(PERSONA_RANGES):
                mask = did_share & (per == pid)
                if mask.any():
                    # Scale click range by scenario click_mult
                    sc_min = max(1, int(cmin * sp.click_mult))
                    sc_max = max(sc_min + 1, int(cmax * sp.click_mult))
                    clicks[mask] = rng.integers(sc_min, sc_max + 1, int(mask.sum()))

            gam_sh = did_share & gam
            if gam_sh.any():
                clicks[gam_sh] = np.minimum(
                    clicks[gam_sh] * config.gamer_click_multiplier, 5000.0
                )

            click_pts_day = clicks * avg_click_pts
            day_pts += click_pts_day
        pts_clicks_a[idx] += click_pts_day

        # 8. Referrals — scaled by scenario ref_mult, gated on login
        ref_p   = np.clip(0.014 * m * config.referral_conv_rate * sp.ref_mult, 0.0, 0.08)
        did_ref = logged & (rng.random(n_a) < ref_p)
        n_new   = int(did_ref.sum())
        dp_ref  = np.zeros(n_a, dtype=np.float64)

        if n_new > 0 and N + n_new < MAX:
            dp_ref = did_ref.astype(np.float64) * config.pts_referral_each
            day_pts += dp_ref
            pts_ref_a[idx] += dp_ref

            end = N + n_new
            new_segs         = rng.choice(len(sp.seg_shares), n_new, p=sp.seg_shares)
            seg_a[N:end]     = new_segs
            persona_a[N:end] = rng.choice(len(PERSONA_SHARES), n_new, p=PERSONA_SHARES)
            gamer_a[N:end]   = rng.random(n_new) < config.gamer_pct
            join_a[N:end]    = day
            gen_a[N:end]     = np.clip(gen_a[idx[did_ref]] + 1, 0, 10)
            mult_a[N:end]    = SEG_MULTIPLIERS[new_segs].astype(np.float32)
            referrer_a[N:end]= idx[did_ref].astype(np.int32)   # ← who referred them

            # Joining bonus for referred users
            ref_bonus               = float(config.pts_referral_each)
            total_pts[N:end]        = ref_bonus
            week_pts[N:end]         = ref_bonus
            month_pts[N:end]        = ref_bonus
            pts_ref_a[N:end]        = ref_bonus

            total_referrals += n_new
            N                = end

        # Update cumulative points
        total_pts[idx] += day_pts
        week_pts[idx]  += day_pts
        month_pts[idx] += day_pts

        # ── Per-day event capture (only users who earned > 0) ─
        earners = day_pts > 0
        if earners.any():
            ei   = idx[earners]          # global user indices
            n_ei = int(earners.sum())
            ev_user.extend(ei.tolist())
            ev_day.extend([day + 1] * n_ei)
            ev_login.extend(logged[earners].tolist())
            ev_streak.extend(streak_a[ei].tolist())
            ev_pl.extend(dp_login[earners].tolist())
            ev_ps.extend(bonus[earners].tolist())
            ev_pp.extend(dp_push[earners].tolist())
            ev_ptr.extend(dp_tr[earners].tolist())
            ev_pts_ts.extend(dp_ts[earners].tolist())
            ev_psh.extend(dp_sh[earners].tolist())
            ev_pck.extend(click_pts_day[earners].tolist())
            ev_prf.extend(dp_ref[earners].tolist())
            ev_tot.extend(day_pts[earners].tolist())
            ev_cum.extend(total_pts[ei].tolist())   # after update

        # ── Tier upgrades (all N users, vectorized, max 1 upgrade/user/day) ─
        tc_s = float(config.tier_silver_cost)
        tc_g = float(config.tier_gold_cost)
        tc_p = float(config.tier_platinum_cost)
        rate = config.tier_upgrade_rate * sp.tier_rate_mult  # scenario-scaled
        tp_n = total_pts[:N]
        tr_n = tier_a[:N]
        upgraded_today = np.zeros(N, dtype=bool)

        # None → Silver
        ns = (~upgraded_today) & (tr_n == 0) & (tp_n >= tc_s) & (rng.random(N) < rate)
        tier_a[:N]            = np.where(ns, 1, tr_n)
        total_pts[:N]         -= ns * tc_s
        pts_burned_tier_a[:N] += ns * tc_s
        upgraded_today        |= ns

        # Silver → Gold (use updated tier_a)
        sg = (~upgraded_today) & (tier_a[:N] == 1) & (tp_n >= tc_g) & (rng.random(N) < rate)
        tier_a[:N]            = np.where(sg, 2, tier_a[:N])
        total_pts[:N]         -= sg * tc_g
        pts_burned_tier_a[:N] += sg * tc_g
        upgraded_today        |= sg

        # Gold → Platinum
        gp = (~upgraded_today) & (tier_a[:N] == 2) & (tp_n >= tc_p) & (rng.random(N) < rate)
        tier_a[:N]            = np.where(gp, 3, tier_a[:N])
        total_pts[:N]         -= gp * tc_p
        pts_burned_tier_a[:N] += gp * tc_p

        # Append tier info to matching event rows (earners only)
        if earners.any():
            ei = idx[earners]
            ev_tier_after.extend(tier_a[ei].tolist())
            ev_pts_burned_day.extend(pts_burned_tier_a[ei].tolist())

        # Daily aggregate record
        daily_records.append({
            'day':         day + 1,
            'new_users':   n_new if n_new else 0,
            'total_users': N,
            'pts_awarded': float(day_pts.sum()),
            'n_active':    n_a,
        })

        # Weekly leaderboard snapshot (every 7 days)
        if (day + 1) % 7 == 0:
            wk_pts   = week_pts[:N].copy()
            top20    = np.argsort(wk_pts)[-20:][::-1]
            weekly_lb.append({
                'week':      (day + 1) // 7,
                'day_end':   day + 1,
                'user_ids':  top20.tolist(),
                'points':    wk_pts[top20].tolist(),
                'segments':  [SEG_NAMES[int(seg_a[i])] for i in top20],
                'join_days': join_a[top20].tolist(),
                'gens':      gen_a[top20].tolist(),
            })
            week_pts[:N] = 0.0   # ← reset for next week

        # Monthly leaderboard snapshot (every 30 days)
        if (day + 1) % 30 == 0:
            mo_pts   = month_pts[:N].copy()
            top20    = np.argsort(mo_pts)[-20:][::-1]
            monthly_lb.append({
                'month':     (day + 1) // 30,
                'day_end':   day + 1,
                'user_ids':  top20.tolist(),
                'points':    mo_pts[top20].tolist(),
                'segments':  [SEG_NAMES[int(seg_a[i])] for i in top20],
                'join_days': join_a[top20].tolist(),
                'gens':      gen_a[top20].tolist(),
            })
            month_pts[:N] = 0.0  # ← reset for next month

    # ── Build DataFrames ──────────────────────────────────────
    users_df = pd.DataFrame({
        'user_id':    np.arange(N),
        'segment':    [SEG_NAMES[int(s)] for s in seg_a[:N]],
        'seg_id':     seg_a[:N].astype(int),
        'persona':    [PERSONA_NAMES[int(p)] for p in persona_a[:N]],
        'is_gamer':   gamer_a[:N],
        'join_day':   join_a[:N].astype(int),
        'generation': gen_a[:N].astype(int),
        'tier':       tier_a[:N].astype(int),
        'pts_burned_tier': pts_burned_tier_a[:N].astype(float),
        'total_pts':  total_pts[:N].astype(float),
        'pts_login':  pts_login_a[:N].astype(float),
        'pts_streak': pts_streak_a[:N].astype(float),
        'pts_push':   pts_push_a[:N].astype(float),
        'pts_trailer':pts_trailer_a[:N].astype(float),
        'pts_teaser': pts_teaser_a[:N].astype(float),
        'pts_share':  pts_share_a[:N].astype(float),
        'pts_clicks': pts_clicks_a[:N].astype(float),
        'pts_ref':    pts_ref_a[:N].astype(float),
    })

    daily_df = pd.DataFrame(daily_records)
    daily_df['cum_pts']   = daily_df['pts_awarded'].cumsum()
    daily_df['cum_users'] = daily_df['total_users']

    # All-time top-10
    top10    = np.argsort(total_pts[:N])[-10:][::-1]
    alltime_lb = {
        'user_ids':  top10.tolist(),
        'points':    total_pts[top10].tolist(),
        'segments':  [SEG_NAMES[int(seg_a[i])] for i in top10],
        'join_days': join_a[top10].tolist(),
        'gens':      gen_a[top10].tolist(),
    }

    # ── Raffle simulation (Stake & Win) ───────────────────────
    thresholds = config.prize_thresholds()
    n_winners  = config.prize_winners()
    tp_work    = total_pts[:N].copy().astype(np.float64)   # working copy
    raffle_rows = []

    for prize in PRIZES:
        pid    = prize['id']
        label  = prize['label']
        thresh = thresholds[pid]
        n_win  = n_winners[pid]

        elig_mask  = tp_work >= thresh
        elig_idx   = np.where(elig_mask)[0]
        n_elig     = len(elig_idx)

        if n_elig == 0:
            tickets   = np.array([])
            gini_val  = 0.0
            act_winners = []
            total_tix = 0
        else:
            tickets   = np.floor(tp_work[elig_idx] / thresh).astype(np.float64)
            gini_val  = gini_coefficient(tickets)
            total_tix = int(tickets.sum())

            n_draw    = min(n_win, n_elig)
            t_sum     = tickets.sum()
            probs     = tickets / t_sum if t_sum > 0 else np.ones(n_elig) / n_elig
            w_local   = rng.choice(n_elig, size=n_draw, replace=False, p=probs)
            act_winners = elig_idx[w_local].tolist()

            # Deduct threshold from winners (keep excess)
            for wi in act_winners:
                tp_work[wi] = max(0.0, tp_work[wi] - thresh)

        elig_pct = n_elig / N * 100
        med_pts  = float(np.median(total_pts[:N][total_pts[:N] > 0])) if (total_pts[:N] > 0).any() else 1.0
        avg_day  = med_pts / D
        days_est = thresh / avg_day if avg_day > 0 else 999

        elig_score = min(100.0, elig_pct * 2.0)
        gini_score = 100.0 * (1.0 - gini_val)
        fair_score = 0.5 * elig_score + 0.5 * gini_score

        raffle_rows.append({
            'prize':          label,
            'prize_id':       pid,
            'tier':           prize['tier'],
            'threshold':      thresh,
            'n_winners':      n_win,
            'n_eligible':     n_elig,
            'eligible_pct':   round(elig_pct, 1),
            'total_tickets':  total_tix,
            'gini':           round(gini_val, 3),
            'fairness_score': round(fair_score, 1),
            'days_to_reach':  round(days_est, 1),
            'n_actual_winners': min(n_win, n_elig),
        })

    raffle_df = pd.DataFrame(raffle_rows)

    # ── Referral generation breakdown ─────────────────────────
    ref_gen_df = users_df.groupby('generation').agg(
        count=('user_id', 'count'),
        avg_pts=('total_pts', 'mean'),
        median_pts=('total_pts', 'median'),
    ).reset_index()

    # ── K-factor ──────────────────────────────────────────────
    k_factor = round(total_referrals / config.seed_users, 3)

    # ── Leaderboard fairness: how often do new users appear? ──
    new_user_spots = 0
    total_spots    = 0
    for wk in weekly_lb:
        wk_start = (wk['week'] - 1) * 7
        for jd in wk['join_days']:
            total_spots += 1
            if int(jd) >= wk_start - 7:   # joined in the past week or this week
                new_user_spots += 1
    new_user_lb_pct = round(new_user_spots / max(total_spots, 1) * 100, 1)

    fairness = {
        'avg_fairness_score': round(float(raffle_df['fairness_score'].mean()), 1),
        'worst_prize':        raffle_df.loc[raffle_df['fairness_score'].idxmin(), 'prize'],
        'best_prize':         raffle_df.loc[raffle_df['fairness_score'].idxmax(), 'prize'],
        'new_user_lb_pct':    new_user_lb_pct,
        'total_referrals':    total_referrals,
        'k_factor':           k_factor,
        'gini_overall':       round(gini_coefficient(total_pts[:N].astype(np.float64)), 3),
        'pct_any_eligible':   round((total_pts[:N] >= min(thresholds.values())).sum() / N * 100, 1),
    }

    # ── Build events DataFrame ────────────────────────────────
    events_df = pd.DataFrame({
        'user_id':        ev_user,
        'day':            ev_day,
        'did_login':      ev_login,
        'streak_count':   ev_streak,
        'pts_login':      ev_pl,
        'pts_streak':     ev_ps,
        'pts_push':       ev_pp,
        'pts_trailer':    ev_ptr,
        'pts_teaser':     ev_pts_ts,
        'pts_share':      ev_psh,
        'pts_clicks':     ev_pck,
        'pts_ref':        ev_prf,
        'pts_day_total':  ev_tot,
        'cum_pts':        ev_cum,
        'tier_after':     ev_tier_after,
        'pts_burned_day': ev_pts_burned_day,
    })

    # ── Referrer series (index=user_id, value=referrer_id or NaN) ─
    ref_arr = referrer_a[:N].astype('float64')
    ref_arr[ref_arr == -1] = np.nan
    referrer_series = pd.Series(ref_arr, name='referrer_id')

    return dict(
        users_df=users_df,
        daily_df=daily_df,
        raffle_df=raffle_df,
        weekly_lb=weekly_lb,
        monthly_lb=monthly_lb,
        alltime_lb=alltime_lb,
        fairness=fairness,
        ref_gen_df=ref_gen_df,
        events_df=events_df,
        referrer_series=referrer_series,
        config=config,
        n_total=N,
        k_factor=k_factor,
    )


# ── Run 3 scenarios in one call ───────────────────────────────
def simulate_all_scenarios(config: SimConfig):
    results = {}
    for sc in ['Pessimistic', 'Realistic', 'Optimistic']:
        cfg        = SimConfig(**{**vars(config), 'scenario': sc})
        results[sc] = simulate(cfg)
    return results
