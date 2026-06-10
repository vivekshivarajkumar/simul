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
    {'id': 'ask_crew',          'label': '🎙️ Ask the Crew',                'tier': 'bronze', 'day': 10},
    {'id': 'tshirt',            'label': '👕 T-Shirt (Round 1 · Day 30)',  'tier': 'bronze', 'day': 30},
    {'id': 'private_screening', 'label': '🎬 Private Screening',           'tier': 'silver', 'day': 40},
    {'id': 'success_party',     'label': '🥂 Success Party',               'tier': 'silver', 'day': 50},
    {'id': 'hoodie',            'label': '🧥 Hoodie (Round 2 · Day 60)',   'tier': 'silver', 'day': 60},
    {'id': 'meet_greet',        'label': '🤝 Meet & Greet with Actors',    'tier': 'gold', 'day': 70},
    {'id': 'audio_launch',      'label': '🎤 Audio Launch',                'tier': 'gold', 'day': 75},
    {'id': 'premiere',          'label': '🎭 Exclusive Premiere Show',     'tier': 'gold', 'day': 80},
    {'id': 'shooting_spot',     'label': '🎬 Shooting Spot Visit',        'tier': 'platinum', 'day': 85},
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

TIER_COLORS    = {'bronze': '#cd7f32', 'silver': '#b0b8c1', 'gold': '#f59e0b', 'platinum': '#c084fc'}
MAX_CLICKS_PER_SHARE = 100
MAX_RAFFLE_TICKETS_PER_PRIZE = 5


def _prize_day(prize: dict, campaign_days: int) -> int:
    """Campaign day when a prize raffle is drawn."""
    return int(np.clip(prize.get('day', campaign_days), 1, max(campaign_days, 1)))


def _apply_engagement_transitions(
    seg_a: np.ndarray,
    mult_a: np.ndarray,
    inactive_days_a: np.ndarray,
    idx: np.ndarray,
    active_today: np.ndarray,
    strong_today: np.ndarray,
    enabled: bool,
) -> tuple[int, int]:
    """Decay inactive users and reactivate users with strong engagement."""
    if len(idx) == 0:
        return 0, 0

    inactive_days_a[idx] = np.where(active_today, 0, inactive_days_a[idx] + 1)
    if not enabled:
        return 0, 0

    cur_inactive = inactive_days_a[idx]
    cur_seg = seg_a[idx]

    decay_today = (
        (~active_today)
        & np.isin(cur_inactive, [7, 14, 30])
        & (cur_seg < len(SEG_NAMES) - 1)
    )
    if decay_today.any():
        decayed_idx = idx[decay_today]
        seg_a[decayed_idx] += 1

    reactivate_today = active_today & strong_today & (cur_seg > 0)
    if reactivate_today.any():
        reactivated_idx = idx[reactivate_today]
        seg_a[reactivated_idx] -= 1

    changed_idx = idx[decay_today | reactivate_today]
    if len(changed_idx) > 0:
        mult_a[changed_idx] = SEG_MULTIPLIERS[seg_a[changed_idx]]

    return int(decay_today.sum()), int(reactivate_today.sum())


@dataclass
class MovieCampaign:
    campaign_id: str
    movie_name: str
    start_day: int
    duration_days: int


DEFAULT_MOVIE_CAMPAIGNS = (
    MovieCampaign('superhero', 'Superhero', 0, 90),
    MovieCampaign('ninja', 'Ninja', 60, 90),
    MovieCampaign('spiderman', 'Spiderman', 120, 90),
    MovieCampaign('space_saga', 'Space Saga', 180, 90),
    MovieCampaign('detective', 'Detective', 240, 90),
)


# ── Configuration dataclass ──────────────────────────────────
@dataclass
class SimConfig:
    # Campaign
    seed_users:    int   = 10_000
    campaign_days: int   = 90
    random_seed:   int   = 42
    scenario:      str   = 'Realistic'
    active_campaign_ids: tuple = ('superhero',)

    # Action points
    pts_push_notif:    int = 50
    pts_daily_login:   int = 100
    pts_watch_trailer: int = 250
    pts_watch_teaser:  int = 250
    pts_watch_promo:   int = 250
    pts_share_content: int = 30
    pts_ugc_social:    int = 1_000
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
    invite_task_required_friends: int = 5
    pts_invite_task: int = 1_500

    # Campaign primary task completion rates
    trailer_completion_rate: float = 0.55
    teaser_completion_rate:  float = 0.50
    promo_completion_rate:   float = 0.45
    invite_task_completion_rate: float = 0.85
    ugc_completion_rate: float = 0.20
    ugc_verification_rate: float = 0.20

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

    # Daily quiz settings
    quiz_per_day:            int   = 1       # quizzes that run each day
    quiz_participation_rate: float = 0.30    # fraction of logged-in users who attempt each quiz
    quiz_question_pts:       tuple = (100, 100, 100, 100)  # pts per question (variable length)

    # Engagement state transitions
    engagement_decay_enabled: bool = True

    # Optional override — set from UI sliders to bypass hardcoded scenario defaults
    scenario_params_override: object = None  # ScenarioParams | None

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


def _campaign_tasks_ready_mask(
    n_users: int,
    config: 'SimConfig',
    trailer_done: np.ndarray,
    teaser_done: np.ndarray,
    promo_done: np.ndarray,
    invite_done: np.ndarray,
) -> np.ndarray:
    """Users who completed primary campaign tasks required for this movie's raffles."""
    ready = (
        trailer_done[:n_users]
        & teaser_done[:n_users]
        & promo_done[:n_users]
    )
    if config.invite_task_required_friends > 0 and config.pts_invite_task > 0:
        ready &= invite_done[:n_users]
    return ready


def _new_user_lb_pct(weekly_lb: List[dict]) -> float:
    """Share of weekly top-20 spots held by users who joined within a week of that snapshot."""
    new_user_spots = 0
    total_spots = 0
    for wk in weekly_lb:
        wk_start = int(wk.get('day_end', wk['week'] * 7)) - 6
        for jd in wk['join_days']:
            total_spots += 1
            if int(jd) >= wk_start - 7:
                new_user_spots += 1
    return round(new_user_spots / max(total_spots, 1) * 100, 1)


# ── Main simulation ──────────────────────────────────────────
def simulate(config: SimConfig):
    if len(config.active_campaign_ids) > 0:
        return simulate_movie_campaigns(config)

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
    pts_promo_a   = np.zeros(MAX, dtype=np.float32)
    pts_share_a   = np.zeros(MAX, dtype=np.float32)
    pts_clicks_a  = np.zeros(MAX, dtype=np.float32)
    pts_ugc_a     = np.zeros(MAX, dtype=np.float32)
    pts_ref_a     = np.zeros(MAX, dtype=np.float32)
    pts_quiz_a    = np.zeros(MAX, dtype=np.float32)
    pts_invite_task_a = np.zeros(MAX, dtype=np.float32)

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
    ev_ppm    = []   # pts_promo
    ev_psh    = []   # pts_share
    ev_pck    = []   # pts_clicks
    ev_pug    = []   # pts_ugc
    ev_prf    = []   # pts_ref
    ev_pqz    = []   # pts_quiz
    ev_pit    = []   # pts_invite_task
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
    inactive_days_a = np.zeros(MAX, dtype=np.int16)
    push_done  = np.zeros(MAX, dtype=bool)
    referral_count_a = np.zeros(MAX, dtype=np.int16)
    referral_reward_paid_a = np.zeros(MAX, dtype=bool)
    invite_task_done = np.zeros(MAX, dtype=bool)
    task_trailer_done = np.zeros(MAX, dtype=bool)
    task_teaser_done  = np.zeros(MAX, dtype=bool)
    task_promo_done   = np.zeros(MAX, dtype=bool)
    task_share_done   = np.zeros(MAX, dtype=bool)
    task_clicks_done  = np.zeros(MAX, dtype=bool)
    task_ugc_done     = np.zeros(MAX, dtype=bool)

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
    prize_days = { _prize_day(prize, D) for prize in PRIZES }
    prize_point_snapshots = {}
    prize_ready_snapshots = {}

    # ── Day loop ──────────────────────────────────────────────
    for day in range(D):
        active_mask = join_a[:N] <= day
        idx         = np.where(active_mask)[0]
        n_a         = len(idx)

        if n_a == 0:
            daily_records.append({
                'day': day + 1, 'new_users': 0,
                'total_users': N, 'pts_awarded': 0.0, 'n_active': 0,
                'n_decayed': 0, 'n_reactivated': 0,
            })
            continue

        m       = mult_a[idx].astype(np.float64)
        rate_scale = m / max(float((sp.seg_shares * SEG_MULTIPLIERS).sum()), 0.001)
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

        # 4. Watch full trailer — explicit campaign completion target over campaign duration
        tr_target = np.clip(config.trailer_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
        tr_p      = 1.0 - np.power(1.0 - tr_target, 1.0 / max(D, 1))
        did_tr    = rng.random(n_a) < tr_p
        dp_tr     = did_tr.astype(np.float64) * config.pts_watch_trailer
        day_pts  += dp_tr
        pts_trailer_a[idx] += dp_tr
        task_trailer_done[idx[did_tr]] = True

        # 5. Watch teaser — explicit campaign completion target over campaign duration
        ts_target = np.clip(config.teaser_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
        ts_p      = 1.0 - np.power(1.0 - ts_target, 1.0 / max(D, 1))
        did_ts    = rng.random(n_a) < ts_p
        dp_ts     = did_ts.astype(np.float64) * config.pts_watch_teaser
        day_pts  += dp_ts
        pts_teaser_a[idx] += dp_ts
        task_teaser_done[idx[did_ts]] = True

        # 5b. Watch promo — explicit campaign completion target over campaign duration
        pr_target = np.clip(config.promo_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
        pr_p      = 1.0 - np.power(1.0 - pr_target, 1.0 / max(D, 1))
        did_pr    = rng.random(n_a) < pr_p
        dp_pr     = did_pr.astype(np.float64) * config.pts_watch_promo
        day_pts  += dp_pr
        pts_promo_a[idx] += dp_pr
        task_promo_done[idx[did_pr]] = True

        # 6. Share content — scaled by scenario share_mult
        sh_p      = np.clip(0.22 * m / 2.5 * 4.0 / D * sp.share_mult, 0.0, 0.12)
        did_share = rng.random(n_a) < sh_p
        dp_sh     = did_share.astype(np.float64) * config.pts_share_content
        day_pts  += dp_sh
        pts_share_a[idx] += dp_sh
        task_share_done[idx[did_share]] = True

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
                clicks[gam_sh] = clicks[gam_sh] * config.gamer_click_multiplier
            clicks = np.minimum(clicks, MAX_CLICKS_PER_SHARE)

            click_pts_day = clicks * avg_click_pts
            day_pts += click_pts_day
        pts_clicks_a[idx] += click_pts_day
        got_clicks = click_pts_day > 0
        task_clicks_done[idx[got_clicks]] = True

        # 8. Referrals — scaled by scenario ref_mult, gated on login
        ref_p   = np.clip(0.014 * m * config.referral_conv_rate * sp.ref_mult, 0.0, 0.08)
        did_ref = logged & (rng.random(n_a) < ref_p)
        n_new   = int(did_ref.sum())
        dp_ref  = np.zeros(n_a, dtype=np.float64)

        if n_new > 0 and N + n_new < MAX:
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

        # 9. Movie invite task — user sends the required invites (not installs)
        dp_invite_task = np.zeros(n_a, dtype=np.float64)
        if config.invite_task_required_friends > 0 and config.pts_invite_task > 0:
            invite_target = np.clip(config.invite_task_completion_rate * rate_scale, 0.0, 0.99)
            invite_p = 1.0 - np.power(1.0 - invite_target, 1.0 / max(D, 1))
            task_completed = (~invite_task_done[idx]) & (rng.random(n_a) < invite_p)
            if task_completed.any():
                dp_invite_task = task_completed.astype(np.float64) * config.pts_invite_task
                day_pts += dp_invite_task
                pts_invite_task_a[idx] += dp_invite_task
                invite_task_done[idx[task_completed]] = True

        # 9a. Optional UGC social post — campaign-specific, not required for raffles.
        dp_ugc = np.zeros(n_a, dtype=np.float64)
        did_ugc = np.zeros(n_a, dtype=bool)
        if config.pts_ugc_social > 0 and config.ugc_completion_rate > 0:
            # Users may submit multiple UGC posts; only verified posts earn points.
            # Most submissions are rejected because accounts may be private,
            # unmapped to the user, or the post may not satisfy campaign rules.
            ugc_submit_target = np.clip(config.ugc_completion_rate * rate_scale * sp.share_mult, 0.0, 3.0)
            ugc_submit_p = np.clip(ugc_submit_target / max(D, 1), 0.0, 0.35)
            ugc_verify_p = np.clip(config.ugc_verification_rate, 0.0, 1.0)
            submitted_ugc = rng.random(n_a) < ugc_submit_p
            did_ugc = submitted_ugc & (rng.random(n_a) < ugc_verify_p)
            if did_ugc.any():
                dp_ugc = did_ugc.astype(np.float64) * config.pts_ugc_social
                day_pts += dp_ugc
                pts_ugc_a[idx] += dp_ugc
                task_ugc_done[idx[did_ugc]] = True

        # 9b. Quality referral reward — referrer is paid only after the referred user
        # completes at least one primary campaign task.
        primary_task_done_today = did_tr | did_ts | did_pr | (dp_invite_task > 0) | did_ugc
        quality_referees = idx[
            primary_task_done_today
            & (referrer_a[idx] >= 0)
            & (~referral_reward_paid_a[idx])
        ]
        if len(quality_referees) > 0:
            referrers = referrer_a[quality_referees].astype(np.int32)
            pos_by_user = np.full(MAX, -1, dtype=np.int32)
            pos_by_user[idx] = np.arange(n_a, dtype=np.int32)
            referrer_pos = pos_by_user[referrers]
            valid = referrer_pos >= 0
            if valid.any():
                bonus = np.zeros(n_a, dtype=np.float64)
                np.add.at(bonus, referrer_pos[valid], float(config.pts_referral_each))
                day_pts += bonus
                dp_ref += bonus
                pts_ref_a[idx] += bonus
                np.add.at(referral_count_a, referrers[valid], 1)
                referral_reward_paid_a[quality_referees[valid]] = True

        # 10. Daily quiz — runs quiz_per_day times each day
        # Only logged-in users may participate; per-question answer rate is segment-weighted.
        dp_quiz = np.zeros(n_a, dtype=np.float64)
        if config.quiz_per_day > 0 and len(config.quiz_question_pts) > 0:
            # segment engagement multiplier mapped to [0,1] answer-probability range
            seg_eng = np.clip((m / 2.5), 0.1, 1.0)   # 0.1 (Dormant) → 1.0 (Super Fan)
            for _ in range(config.quiz_per_day):
                # Step 1: who participates? — must be logged in, then probabilistic
                part_mask = logged & (rng.random(n_a) < config.quiz_participation_rate)
                if not part_mask.any():
                    continue
                # Step 2: per question, answer correctly with segment-weighted probability
                #   Super Fan → ~85%, Engaged → ~72%, Casual → ~55%, Passive → ~40%, Dormant → ~28%
                q_correct_prob = np.clip(0.25 + 0.60 * seg_eng, 0.25, 0.90)
                for q_val in config.quiz_question_pts:
                    answered = part_mask & (rng.random(n_a) < q_correct_prob)
                    dp_quiz += answered.astype(np.float64) * float(q_val)
        day_pts += dp_quiz
        pts_quiz_a[idx] += dp_quiz.astype(np.float32)

        # Update cumulative points
        total_pts[idx] += day_pts
        week_pts[idx]  += day_pts
        month_pts[idx] += day_pts

        active_today = (day_pts > 0) | logged
        strong_today = (
            (day_pts >= 1000.0)
            | (logged & (new_s >= 7))
            | did_ref
            | (dp_invite_task > 0)
            | (dp_ugc > 0)
            | (dp_quiz >= float(sum(config.quiz_question_pts)))
        )
        n_decayed, n_reactivated = _apply_engagement_transitions(
            seg_a, mult_a, inactive_days_a, idx,
            active_today, strong_today,
            config.engagement_decay_enabled,
        )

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
            ev_ppm.extend(dp_pr[earners].tolist())
            ev_psh.extend(dp_sh[earners].tolist())
            ev_pck.extend(click_pts_day[earners].tolist())
            ev_pug.extend(dp_ugc[earners].tolist())
            ev_prf.extend(dp_ref[earners].tolist())
            ev_pqz.extend(dp_quiz[earners].tolist())
            ev_pit.extend(dp_invite_task[earners].tolist())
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

        if (day + 1) in prize_days:
            prize_point_snapshots[day + 1] = total_pts[:N].copy().astype(np.float64)
            prize_ready_snapshots[day + 1] = _campaign_tasks_ready_mask(
                N, config,
                task_trailer_done, task_teaser_done, task_promo_done,
                invite_task_done,
            )

        # Daily aggregate record
        daily_records.append({
            'day':         day + 1,
            'new_users':   n_new if n_new else 0,
            'total_users': N,
            'pts_awarded': float(day_pts.sum()),
            'n_active':    n_a,
            'n_decayed':   n_decayed,
            'n_reactivated': n_reactivated,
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

    campaign_tasks_ready = _campaign_tasks_ready_mask(
        N, config,
        task_trailer_done, task_teaser_done, task_promo_done,
        invite_task_done,
    )

    # ── Build DataFrames ──────────────────────────────────────
    users_df = pd.DataFrame({
        'user_id':    np.arange(N),
        'segment':    [SEG_NAMES[int(s)] for s in seg_a[:N]],
        'seg_id':     seg_a[:N].astype(int),
        'persona':    [PERSONA_NAMES[int(p)] for p in persona_a[:N]],
        'is_gamer':   gamer_a[:N],
        'join_day':   join_a[:N].astype(int),
        'generation': gen_a[:N].astype(int),
        'inactive_days': inactive_days_a[:N].astype(int),
        'tier':       tier_a[:N].astype(int),
        'pts_burned_tier': pts_burned_tier_a[:N].astype(float),
        'total_pts':  total_pts[:N].astype(float),
        'pts_login':  pts_login_a[:N].astype(float),
        'pts_streak': pts_streak_a[:N].astype(float),
        'pts_push':   pts_push_a[:N].astype(float),
        'pts_trailer':pts_trailer_a[:N].astype(float),
        'pts_teaser': pts_teaser_a[:N].astype(float),
        'pts_promo':  pts_promo_a[:N].astype(float),
        'pts_share':  pts_share_a[:N].astype(float),
        'pts_clicks': pts_clicks_a[:N].astype(float),
        'pts_ugc':    pts_ugc_a[:N].astype(float),
        'pts_ref':    pts_ref_a[:N].astype(float),
        'pts_quiz':   pts_quiz_a[:N].astype(float),
        'pts_invite_task': pts_invite_task_a[:N].astype(float),
        'invite_task_completed': invite_task_done[:N],
        'task_trailer_done': task_trailer_done[:N],
        'task_teaser_done': task_teaser_done[:N],
        'task_promo_done': task_promo_done[:N],
        'task_share_done': task_share_done[:N],
        'task_clicks_done': task_clicks_done[:N],
        'task_ugc_done': task_ugc_done[:N],
        'campaign_tasks_complete': campaign_tasks_ready,
        'successful_referrals': referral_count_a[:N].astype(int),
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
    raffle_spent = np.zeros(N, dtype=np.float64)
    raffle_rows = []

    for prize in sorted(PRIZES, key=lambda p: _prize_day(p, D)):
        pid    = prize['id']
        label  = prize['label']
        thresh = thresholds[pid]
        n_win  = n_winners[pid]
        prize_day = _prize_day(prize, D)
        tp_at_draw = prize_point_snapshots.get(prize_day, total_pts[:N].copy().astype(np.float64))
        ready_at_draw = prize_ready_snapshots.get(prize_day, campaign_tasks_ready[:len(tp_at_draw)])
        n_draw_users = len(tp_at_draw)
        tp_work = np.maximum(0.0, tp_at_draw - raffle_spent[:n_draw_users])

        pts_elig_mask = tp_work >= thresh
        elig_mask     = pts_elig_mask & ready_at_draw
        elig_idx      = np.where(elig_mask)[0]
        n_elig        = len(elig_idx)
        n_pts_elig    = int(pts_elig_mask.sum())

        if n_elig == 0:
            tickets   = np.array([])
            gini_val  = 0.0
            act_winners = []
            total_tix = 0
        else:
            tickets   = np.minimum(
                np.floor(tp_work[elig_idx] / thresh),
                MAX_RAFFLE_TICKETS_PER_PRIZE,
            ).astype(np.float64)
            gini_val  = gini_coefficient(tickets)
            total_tix = int(tickets.sum())

            n_draw    = min(n_win, n_elig)
            t_sum     = tickets.sum()
            probs     = tickets / t_sum if t_sum > 0 else np.ones(n_elig) / n_elig
            w_local   = rng.choice(n_elig, size=n_draw, replace=False, p=probs)
            act_winners = elig_idx[w_local].tolist()

            # Deduct threshold from winners (keep excess)
            for wi in act_winners:
                raffle_spent[wi] += thresh

        elig_pct = n_elig / max(n_draw_users, 1) * 100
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
            'prize_day':      prize_day,
            'threshold':      thresh,
            'n_winners':      n_win,
            'n_eligible':     n_elig,
            'n_pts_eligible': n_pts_elig,
            'n_blocked_by_tasks': max(n_pts_elig - n_elig, 0),
            'eligible_pct':   round(elig_pct, 1),
            'total_tickets':  total_tix,
            'gini':           round(gini_val, 3),
            'fairness_score': round(fair_score, 1),
            'days_to_reach':  round(days_est, 1),
            'n_actual_winners': min(n_win, n_elig),
            'actual_winners_list': act_winners,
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

    new_user_lb_pct = _new_user_lb_pct(weekly_lb)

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
        'pts_promo':      ev_ppm,
        'pts_share':      ev_psh,
        'pts_clicks':     ev_pck,
        'pts_ugc':        ev_pug,
        'pts_ref':        ev_prf,
        'pts_quiz':       ev_pqz,
        'pts_invite_task': ev_pit,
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


def _selected_movie_campaigns(active_campaign_ids: tuple) -> List[MovieCampaign]:
    selected = [
        campaign for campaign in DEFAULT_MOVIE_CAMPAIGNS
        if campaign.campaign_id in active_campaign_ids
    ]
    missing = [
        campaign_id for campaign_id in active_campaign_ids
        if campaign_id not in {campaign.campaign_id for campaign in DEFAULT_MOVIE_CAMPAIGNS}
    ]
    if missing:
        raise ValueError(f"Unknown campaign IDs: {missing}")
    if not selected:
        raise ValueError("Select at least one movie campaign to simulate.")
    return selected


def _campaign_result_config(config: SimConfig, campaign: MovieCampaign, campaign_index: int) -> SimConfig:
    cfg_values = vars(config).copy()
    cfg_values['campaign_days'] = campaign.duration_days
    cfg_values['random_seed'] = int(config.random_seed + campaign_index * 997)
    cfg_values['active_campaign_ids'] = ()
    return SimConfig(**cfg_values)


def _campaign_daily_frame(result: dict, campaign: MovieCampaign, horizon_days: int) -> pd.DataFrame:
    daily = result['daily_df'].copy()
    for col in ('n_decayed', 'n_reactivated'):
        if col not in daily.columns:
            daily[col] = 0
    daily['global_day'] = daily['day'] + campaign.start_day

    frame = pd.DataFrame({'day': np.arange(1, horizon_days + 1, dtype=int)})
    frame = frame.merge(
        daily[['global_day', 'new_users', 'pts_awarded', 'n_active', 'total_users', 'n_decayed', 'n_reactivated']]
            .rename(columns={'global_day': 'day'}),
        on='day',
        how='left',
    )
    frame[['new_users', 'pts_awarded', 'n_active', 'n_decayed', 'n_reactivated']] = (
        frame[['new_users', 'pts_awarded', 'n_active', 'n_decayed', 'n_reactivated']].fillna(0.0)
    )

    campaign_start = campaign.start_day + 1
    campaign_end = campaign.start_day + campaign.duration_days
    final_users = float(result['n_total'])
    active_total = frame['total_users'].ffill()
    frame['total_users'] = np.where(
        frame['day'] < campaign_start,
        0.0,
        np.where(frame['day'] > campaign_end, final_users, active_total),
    )
    frame['total_users'] = frame['total_users'].fillna(0.0)
    return frame


def _aggregate_daily_frames(frames: List[pd.DataFrame], horizon_days: int) -> pd.DataFrame:
    daily = pd.DataFrame({
        'day': np.arange(1, horizon_days + 1, dtype=int),
        'new_users': np.zeros(horizon_days, dtype=float),
        'total_users': np.zeros(horizon_days, dtype=float),
        'pts_awarded': np.zeros(horizon_days, dtype=float),
        'n_active': np.zeros(horizon_days, dtype=float),
        'n_decayed': np.zeros(horizon_days, dtype=float),
        'n_reactivated': np.zeros(horizon_days, dtype=float),
    })
    for frame in frames:
        daily[['new_users', 'total_users', 'pts_awarded', 'n_active', 'n_decayed', 'n_reactivated']] += (
            frame[['new_users', 'total_users', 'pts_awarded', 'n_active', 'n_decayed', 'n_reactivated']]
        )
    daily['new_users'] = daily['new_users'].astype(int)
    daily['total_users'] = daily['total_users'].astype(int)
    daily['n_active'] = daily['n_active'].astype(int)
    daily['n_decayed'] = daily['n_decayed'].astype(int)
    daily['n_reactivated'] = daily['n_reactivated'].astype(int)
    daily['cum_pts'] = daily['pts_awarded'].cumsum()
    daily['cum_users'] = daily['total_users']
    return daily


def _portfolio_leaderboard(users_df: pd.DataFrame, campaign_days: int) -> Dict[str, List[Any]]:
    top10 = users_df.sort_values('total_pts', ascending=False).head(10)
    return {
        'user_ids': top10['user_id'].astype(int).tolist(),
        'points': top10['total_pts'].astype(float).tolist(),
        'segments': top10['segment'].tolist(),
        'join_days': top10['join_day'].astype(int).tolist(),
        'gens': top10['generation'].astype(int).tolist(),
    }


def _aggregate_portfolio_users(campaign_users_df: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated seed users across campaigns into one shared user row."""
    first_cols = [
        'segment', 'seg_id', 'persona', 'is_gamer', 'join_day', 'generation', 'inactive_days',
    ]
    sum_cols = [
        col for col in campaign_users_df.columns
        if col.startswith('pts_') or col in ('total_pts', 'pts_burned_tier', 'successful_referrals')
    ]
    bool_cols = [
        col for col in campaign_users_df.columns
        if col.startswith('task_') or col in ('invite_task_completed', 'campaign_tasks_complete')
    ]

    agg = {col: 'first' for col in first_cols if col in campaign_users_df.columns}
    agg.update({col: 'sum' for col in sum_cols})
    agg.update({col: 'max' for col in bool_cols})
    if 'tier' in campaign_users_df.columns:
        agg['tier'] = 'max'
    if 'campaign_id' in campaign_users_df.columns:
        agg['campaign_id'] = 'nunique'

    users_df = campaign_users_df.groupby('user_id', as_index=False).agg(agg)
    if 'campaign_id' in users_df.columns:
        users_df = users_df.rename(columns={'campaign_id': 'campaign_count'})
    return users_df


def _simulate_movie_campaigns_independent(config: SimConfig) -> dict:
    campaigns = _selected_movie_campaigns(config.active_campaign_ids)
    horizon_days = max(c.start_day + c.duration_days for c in campaigns)

    user_frames = []
    event_frames = []
    daily_frames = []
    raffle_frames = []
    weekly_lb = []
    monthly_lb = []
    referrer_parts = []
    ref_gen_parts = []
    campaign_summaries = []
    next_referral_user_id = config.seed_users

    primary_task_cols = [
        'task_trailer_done', 'task_teaser_done', 'task_promo_done',
        'invite_task_completed',
    ]

    for campaign_index, campaign in enumerate(campaigns):
        campaign_config = _campaign_result_config(config, campaign, campaign_index)
        result = simulate(campaign_config)
        campaign_user_count = int(result['n_total'])
        referral_offset = next_referral_user_id

        def map_user_id(uid: int) -> int:
            uid = int(uid)
            if uid < config.seed_users:
                return uid
            return referral_offset + (uid - config.seed_users)

        users = result['users_df'].copy()
        users['campaign_user_id'] = users['user_id'].astype(int)
        users['user_id'] = users['campaign_user_id'].apply(map_user_id)
        users['join_day'] = users['join_day'].astype(int) + campaign.start_day
        users['campaign_id'] = campaign.campaign_id
        users['campaign_name'] = campaign.movie_name
        users['campaign_start_day'] = campaign.start_day + 1
        users['campaign_end_day'] = campaign.start_day + campaign.duration_days
        user_frames.append(users)

        events = result['events_df'].copy()
        if len(events) > 0:
            events['campaign_user_id'] = events['user_id'].astype(int)
            events['user_id'] = events['campaign_user_id'].apply(map_user_id)
            events['campaign_day'] = events['day'].astype(int)
            events['day'] = events['campaign_day'] + campaign.start_day
            events['campaign_id'] = campaign.campaign_id
            events['campaign_name'] = campaign.movie_name
            event_frames.append(events)

        raffle = result['raffle_df'].copy()
        raffle['campaign_id'] = campaign.campaign_id
        raffle['campaign_name'] = campaign.movie_name
        raffle_frames.append(raffle)

        referrers = result['referrer_series'].copy()
        valid_referrers = referrers.dropna().astype(int)
        referrer_series = pd.Series(np.nan, index=users['user_id'].astype(int), name='referrer_id')
        if len(valid_referrers) > 0:
            mapped_referees = [map_user_id(uid) for uid in valid_referrers.index.astype(int)]
            mapped_referrers = [map_user_id(uid) for uid in valid_referrers.values]
            referrer_series.loc[mapped_referees] = mapped_referrers
        referrer_parts.append(referrer_series)

        ref_gen = result['ref_gen_df'].copy()
        ref_gen['campaign_id'] = campaign.campaign_id
        ref_gen_parts.append(ref_gen)

        daily_frames.append(_campaign_daily_frame(result, campaign, horizon_days))

        for item in result['weekly_lb']:
            lb_item = item.copy()
            lb_item['day_end'] = int(lb_item['day_end']) + campaign.start_day
            lb_item['user_ids'] = [map_user_id(uid) for uid in lb_item['user_ids']]
            lb_item['join_days'] = [int(day) + campaign.start_day for day in lb_item['join_days']]
            lb_item['campaign_id'] = campaign.campaign_id
            lb_item['campaign_name'] = campaign.movie_name
            weekly_lb.append(lb_item)
        for item in result['monthly_lb']:
            lb_item = item.copy()
            lb_item['day_end'] = int(lb_item['day_end']) + campaign.start_day
            lb_item['user_ids'] = [map_user_id(uid) for uid in lb_item['user_ids']]
            lb_item['join_days'] = [int(day) + campaign.start_day for day in lb_item['join_days']]
            lb_item['campaign_id'] = campaign.campaign_id
            lb_item['campaign_name'] = campaign.movie_name
            monthly_lb.append(lb_item)

        task_counts = users[primary_task_cols].astype(bool).sum(axis=1)
        task_dist = task_counts.value_counts().reindex(range(len(primary_task_cols) + 1), fill_value=0)
        task_complete = int(users['campaign_tasks_complete'].sum())
        campaign_summaries.append({
            'campaign_id': campaign.campaign_id,
            'campaign_name': campaign.movie_name,
            'start_day': campaign.start_day + 1,
            'end_day': campaign.start_day + campaign.duration_days,
            'total_users': campaign_user_count,
            'seed_users': config.seed_users,
            'referred_users': max(campaign_user_count - config.seed_users, 0),
            'k_factor': result['k_factor'],
            'total_points': float(result['users_df']['total_pts'].sum()),
            'completed_all_tasks': task_complete,
            'completed_all_tasks_pct': round(task_complete / max(campaign_user_count, 1) * 100, 1),
            **{f'completed_{i}_primary_tasks': int(task_dist.loc[i]) for i in range(len(primary_task_cols) + 1)},
        })
        next_referral_user_id += max(campaign_user_count - config.seed_users, 0)

    campaign_users_df = pd.concat(user_frames, ignore_index=True)
    users_df = _aggregate_portfolio_users(campaign_users_df)
    events_df = pd.concat(event_frames, ignore_index=True) if event_frames else pd.DataFrame()
    daily_df = _aggregate_daily_frames(daily_frames, horizon_days)
    daily_df['total_users'] = config.seed_users + daily_df['new_users'].cumsum()
    daily_df['cum_users'] = daily_df['total_users']
    raffle_df = pd.concat(raffle_frames, ignore_index=True)
    referrer_series = pd.concat(referrer_parts).groupby(level=0).first().sort_index()

    ref_gen_df = users_df.groupby('generation').agg(
        count=('user_id', 'count'),
        avg_pts=('total_pts', 'mean'),
        median_pts=('total_pts', 'median'),
    ).reset_index()

    total_referrals = max(int(len(users_df) - config.seed_users), 0)
    total_seed_users = int(config.seed_users)
    k_factor = round(total_referrals / max(total_seed_users, 1), 3)

    fairness = {
        'avg_fairness_score': round(float(raffle_df['fairness_score'].mean()), 1),
        'worst_prize': raffle_df.loc[raffle_df['fairness_score'].idxmin(), 'prize'],
        'best_prize': raffle_df.loc[raffle_df['fairness_score'].idxmax(), 'prize'],
        'new_user_lb_pct': _new_user_lb_pct(weekly_lb),
        'total_referrals': total_referrals,
        'k_factor': k_factor,
        'gini_overall': round(gini_coefficient(users_df['total_pts'].to_numpy(dtype=np.float64)), 3),
        'pct_any_eligible': round(
            (users_df['total_pts'] >= min(config.prize_thresholds().values())).sum()
            / max(len(users_df), 1) * 100,
            1,
        ),
    }

    portfolio_config = SimConfig(**{
        **vars(config),
        'campaign_days': horizon_days,
        'seed_users': total_seed_users,
    })
    return dict(
        users_df=users_df,
        campaign_users_df=campaign_users_df,
        daily_df=daily_df,
        raffle_df=raffle_df,
        weekly_lb=weekly_lb,
        monthly_lb=monthly_lb,
        alltime_lb=_portfolio_leaderboard(users_df, horizon_days),
        fairness=fairness,
        ref_gen_df=ref_gen_df,
        ref_gen_by_campaign_df=pd.concat(ref_gen_parts, ignore_index=True),
        events_df=events_df,
        referrer_series=referrer_series,
        config=portfolio_config,
        n_total=int(len(users_df)),
        k_factor=k_factor,
        campaigns_df=pd.DataFrame(campaign_summaries),
        is_portfolio=True,
    )


def simulate_movie_campaigns(config: SimConfig) -> dict:
    campaigns = _selected_movie_campaigns(config.active_campaign_ids)
    if len(campaigns) == 1:
        return _simulate_movie_campaigns_independent(config)

    rng = np.random.default_rng(config.random_seed)
    sp = config.scenario_params
    horizon_days = max(c.start_day + c.duration_days for c in campaigns)
    thresholds = config.prize_thresholds()
    n_winners = config.prize_winners()

    max_users = config.seed_users * 12
    n_users = config.seed_users

    seg_a = np.full(max_users, -1, dtype=np.int8)
    persona_a = np.full(max_users, -1, dtype=np.int8)
    gamer_a = np.zeros(max_users, dtype=bool)
    join_a = np.full(max_users, 9999, dtype=np.int16)
    gen_a = np.full(max_users, -1, dtype=np.int8)
    mult_a = np.zeros(max_users, dtype=np.float32)
    referrer_a = np.full(max_users, -1, dtype=np.int32)

    seg_a[:n_users] = rng.choice(len(sp.seg_shares), n_users, p=sp.seg_shares)
    persona_a[:n_users] = rng.choice(len(PERSONA_SHARES), n_users, p=PERSONA_SHARES)
    gamer_a[:n_users] = rng.random(n_users) < config.gamer_pct
    join_a[:n_users] = 0
    gen_a[:n_users] = 0
    mult_a[:n_users] = SEG_MULTIPLIERS[seg_a[:n_users]]

    total_pts = np.zeros(max_users, dtype=np.float32)
    week_pts = np.zeros(max_users, dtype=np.float32)
    month_pts = np.zeros(max_users, dtype=np.float32)
    tier_a = np.zeros(max_users, dtype=np.int8)
    pts_burned_tier_a = np.zeros(max_users, dtype=np.float32)
    streak_a = np.zeros(max_users, dtype=np.int16)
    prev_login = np.zeros(max_users, dtype=bool)
    inactive_days_a = np.zeros(max_users, dtype=np.int16)
    push_done = np.zeros(max_users, dtype=bool)
    successful_referrals_a = np.zeros(max_users, dtype=np.int16)
    referral_reward_paid_a = np.zeros(max_users, dtype=bool)

    pts_login_a = np.zeros(max_users, dtype=np.float32)
    pts_streak_a = np.zeros(max_users, dtype=np.float32)
    pts_push_a = np.zeros(max_users, dtype=np.float32)
    pts_ref_a = np.zeros(max_users, dtype=np.float32)
    pts_quiz_a = np.zeros(max_users, dtype=np.float32)

    campaign_state = {}
    for campaign in campaigns:
        campaign_state[campaign.campaign_id] = dict(
            campaign=campaign,
            pts_trailer=np.zeros(max_users, dtype=np.float32),
            pts_teaser=np.zeros(max_users, dtype=np.float32),
            pts_promo=np.zeros(max_users, dtype=np.float32),
            pts_share=np.zeros(max_users, dtype=np.float32),
            pts_clicks=np.zeros(max_users, dtype=np.float32),
            pts_ugc=np.zeros(max_users, dtype=np.float32),
            pts_invite_task=np.zeros(max_users, dtype=np.float32),
            task_trailer_done=np.zeros(max_users, dtype=bool),
            task_teaser_done=np.zeros(max_users, dtype=bool),
            task_promo_done=np.zeros(max_users, dtype=bool),
            task_share_done=np.zeros(max_users, dtype=bool),
            task_clicks_done=np.zeros(max_users, dtype=bool),
            task_ugc_done=np.zeros(max_users, dtype=bool),
            invite_task_completed=np.zeros(max_users, dtype=bool),
            campaign_tasks_complete=np.zeros(max_users, dtype=bool),
            weekly_lb=[],
            monthly_lb=[],
            prize_point_snapshots={},
            prize_ready_snapshots={},
        )

    click_wts = np.array([0.40, 0.30, 0.15, 0.15])
    click_vals = np.array([
        config.pts_click_trailer, config.pts_click_teaser,
        config.pts_click_poster, config.pts_click_promo,
    ], dtype=np.float32)
    avg_click_pts = float((click_wts * click_vals).sum())
    base_rate_scale = max(float((sp.seg_shares * SEG_MULTIPLIERS).sum()), 0.001)

    daily_records = []
    event_rows = []
    weekly_lb = []
    monthly_lb = []
    total_referrals = 0

    for day in range(horizon_days):
        active_mask = join_a[:n_users] <= day
        idx = np.where(active_mask)[0]
        n_active = len(idx)
        day_new_users = 0
        n_decayed = 0
        n_reactivated = 0
        day_pts_all = np.zeros(n_active, dtype=np.float64)

        if n_active > 0:
            m = mult_a[idx].astype(np.float64)
            rate_scale = m / base_rate_scale

            login_p = np.clip(0.65 * m / 2.5 * sp.login_mult, 0.03, 0.95)
            logged = rng.random(n_active) < login_p
            dp_login = logged.astype(np.float64) * config.pts_daily_login
            day_pts_all += dp_login
            pts_login_a[idx] += dp_login

            old_s = streak_a[idx].astype(np.int32)
            old_prv = prev_login[idx]
            new_s = np.where(logged, np.where(old_prv, old_s + 1, 1), 0)
            streak_a[idx] = new_s.astype(np.int16)
            prev_login[idx] = logged
            bonus = np.zeros(n_active, dtype=np.float64)
            bonus += ((new_s % 7 == 0) & (new_s > 0) & logged) * config.pts_streak_7
            bonus += ((new_s % 15 == 0) & (new_s > 0) & logged) * config.pts_streak_15
            bonus += ((new_s % 30 == 0) & (new_s > 0) & logged) * config.pts_streak_30
            day_pts_all += bonus
            pts_streak_a[idx] += bonus

            not_done = ~push_done[idx]
            push_p = np.clip(0.55 * m / 2.5 * 0.12, 0.0, 0.15)
            did_push = not_done & (rng.random(n_active) < push_p)
            dp_push = did_push.astype(np.float64) * config.pts_push_notif
            day_pts_all += dp_push
            push_done[idx] |= did_push
            pts_push_a[idx] += dp_push

            ref_p = np.clip(0.014 * m * config.referral_conv_rate * sp.ref_mult, 0.0, 0.08)
            did_ref = logged & (rng.random(n_active) < ref_p)
            n_new = int(did_ref.sum())
            dp_ref = np.zeros(n_active, dtype=np.float64)
            if n_new > 0 and n_users + n_new < max_users:
                referrer_ids = idx[did_ref]

                end = n_users + n_new
                new_segs = rng.choice(len(sp.seg_shares), n_new, p=sp.seg_shares)
                seg_a[n_users:end] = new_segs
                persona_a[n_users:end] = rng.choice(len(PERSONA_SHARES), n_new, p=PERSONA_SHARES)
                gamer_a[n_users:end] = rng.random(n_new) < config.gamer_pct
                join_a[n_users:end] = day
                gen_a[n_users:end] = np.clip(gen_a[referrer_ids] + 1, 0, 10)
                mult_a[n_users:end] = SEG_MULTIPLIERS[new_segs].astype(np.float32)
                referrer_a[n_users:end] = referrer_ids.astype(np.int32)
                total_pts[n_users:end] = float(config.pts_referral_each)
                week_pts[n_users:end] = float(config.pts_referral_each)
                month_pts[n_users:end] = float(config.pts_referral_each)
                pts_ref_a[n_users:end] = float(config.pts_referral_each)

                day_new_users = n_new
                total_referrals += n_new
                n_users = end

            dp_quiz = np.zeros(n_active, dtype=np.float64)
            if config.quiz_per_day > 0 and len(config.quiz_question_pts) > 0:
                seg_eng = np.clip((m / 2.5), 0.1, 1.0)
                q_correct_prob = np.clip(0.25 + 0.60 * seg_eng, 0.25, 0.90)
                for _ in range(config.quiz_per_day):
                    part_mask = logged & (rng.random(n_active) < config.quiz_participation_rate)
                    for q_val in config.quiz_question_pts:
                        answered = part_mask & (rng.random(n_active) < q_correct_prob)
                        dp_quiz += answered.astype(np.float64) * float(q_val)
            day_pts_all += dp_quiz
            pts_quiz_a[idx] += dp_quiz

            day_trailer = np.zeros(n_active, dtype=np.float64)
            day_teaser = np.zeros(n_active, dtype=np.float64)
            day_promo = np.zeros(n_active, dtype=np.float64)
            day_share = np.zeros(n_active, dtype=np.float64)
            day_clicks = np.zeros(n_active, dtype=np.float64)
            day_ugc = np.zeros(n_active, dtype=np.float64)
            day_invite = np.zeros(n_active, dtype=np.float64)
            day_campaign_ids = np.full(n_active, '', dtype=object)
            day_campaign_names = np.full(n_active, '', dtype=object)
            day_campaign_days = np.zeros(n_active, dtype=np.int16)
            pos_by_user = np.full(max_users, -1, dtype=np.int32)
            pos_by_user[idx] = np.arange(n_active, dtype=np.int32)

            for state in campaign_state.values():
                campaign = state['campaign']
                if not (campaign.start_day <= day < campaign.start_day + campaign.duration_days):
                    continue
                local_day = day - campaign.start_day
                D = max(campaign.duration_days, 1)
                c_day_pts = np.zeros(n_active, dtype=np.float64)

                not_tr = ~state['task_trailer_done'][idx]
                tr_target = np.clip(config.trailer_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
                did_tr = not_tr & (rng.random(n_active) < (1.0 - np.power(1.0 - tr_target, 1.0 / D)))
                dp_tr = did_tr.astype(np.float64) * config.pts_watch_trailer
                c_day_pts += dp_tr
                state['pts_trailer'][idx] += dp_tr
                state['task_trailer_done'][idx[did_tr]] = True

                not_ts = ~state['task_teaser_done'][idx]
                ts_target = np.clip(config.teaser_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
                did_ts = not_ts & (rng.random(n_active) < (1.0 - np.power(1.0 - ts_target, 1.0 / D)))
                dp_ts = did_ts.astype(np.float64) * config.pts_watch_teaser
                c_day_pts += dp_ts
                state['pts_teaser'][idx] += dp_ts
                state['task_teaser_done'][idx[did_ts]] = True

                not_pr = ~state['task_promo_done'][idx]
                pr_target = np.clip(config.promo_completion_rate * rate_scale * sp.content_mult, 0.0, 0.99)
                did_pr = not_pr & (rng.random(n_active) < (1.0 - np.power(1.0 - pr_target, 1.0 / D)))
                dp_pr = did_pr.astype(np.float64) * config.pts_watch_promo
                c_day_pts += dp_pr
                state['pts_promo'][idx] += dp_pr
                state['task_promo_done'][idx[did_pr]] = True

                not_inv = ~state['invite_task_completed'][idx]
                invite_target = np.clip(config.invite_task_completion_rate * rate_scale, 0.0, 0.99)
                did_inv = not_inv & (rng.random(n_active) < (1.0 - np.power(1.0 - invite_target, 1.0 / D)))
                dp_inv = did_inv.astype(np.float64) * config.pts_invite_task
                c_day_pts += dp_inv
                state['pts_invite_task'][idx] += dp_inv
                state['invite_task_completed'][idx[did_inv]] = True

                dp_ugc = np.zeros(n_active, dtype=np.float64)
                did_ugc = np.zeros(n_active, dtype=bool)
                if config.pts_ugc_social > 0 and config.ugc_completion_rate > 0:
                    ugc_submit_target = np.clip(config.ugc_completion_rate * rate_scale * sp.share_mult, 0.0, 3.0)
                    ugc_submit_p = np.clip(ugc_submit_target / max(D, 1), 0.0, 0.35)
                    ugc_verify_p = np.clip(config.ugc_verification_rate, 0.0, 1.0)
                    submitted_ugc = rng.random(n_active) < ugc_submit_p
                    did_ugc = submitted_ugc & (rng.random(n_active) < ugc_verify_p)
                    dp_ugc = did_ugc.astype(np.float64) * config.pts_ugc_social
                    c_day_pts += dp_ugc
                    state['pts_ugc'][idx] += dp_ugc
                    state['task_ugc_done'][idx[did_ugc]] = True

                primary_task_done_today = did_tr | did_ts | did_pr | did_inv | did_ugc
                quality_referees = idx[
                    primary_task_done_today
                    & (referrer_a[idx] >= 0)
                    & (~referral_reward_paid_a[idx])
                ]
                if len(quality_referees) > 0:
                    referrers = referrer_a[quality_referees].astype(np.int32)
                    referrer_pos = pos_by_user[referrers]
                    valid = referrer_pos >= 0
                    if valid.any():
                        bonus = np.zeros(n_active, dtype=np.float64)
                        np.add.at(bonus, referrer_pos[valid], float(config.pts_referral_each))
                        day_pts_all += bonus
                        dp_ref += bonus
                        pts_ref_a[idx] += bonus
                        np.add.at(successful_referrals_a, referrers[valid], 1)
                        referral_reward_paid_a[quality_referees[valid]] = True

                sh_p = np.clip(0.22 * m / 2.5 * 4.0 / D * sp.share_mult, 0.0, 0.12)
                did_share = rng.random(n_active) < sh_p
                dp_sh = did_share.astype(np.float64) * config.pts_share_content
                c_day_pts += dp_sh
                state['pts_share'][idx] += dp_sh
                state['task_share_done'][idx[did_share]] = True

                click_pts_day = np.zeros(n_active, dtype=np.float64)
                if did_share.any():
                    per = persona_a[idx]
                    gam = gamer_a[idx]
                    clicks = np.zeros(n_active, dtype=np.float64)
                    for pid, (cmin, cmax) in enumerate(PERSONA_RANGES):
                        mask = did_share & (per == pid)
                        if mask.any():
                            sc_min = max(1, int(cmin * sp.click_mult))
                            sc_max = max(sc_min + 1, int(cmax * sp.click_mult))
                            clicks[mask] = rng.integers(sc_min, sc_max + 1, int(mask.sum()))
                    gam_sh = did_share & gam
                    if gam_sh.any():
                        clicks[gam_sh] = clicks[gam_sh] * config.gamer_click_multiplier
                    clicks = np.minimum(clicks, MAX_CLICKS_PER_SHARE)
                    click_pts_day = clicks * avg_click_pts
                    c_day_pts += click_pts_day
                state['pts_clicks'][idx] += click_pts_day
                state['task_clicks_done'][idx[click_pts_day > 0]] = True

                state['campaign_tasks_complete'][:n_users] = _campaign_tasks_ready_mask(
                    n_users, config,
                    state['task_trailer_done'], state['task_teaser_done'],
                    state['task_promo_done'], state['invite_task_completed'],
                )

                day_pts_all += c_day_pts
                day_trailer += dp_tr
                day_teaser += dp_ts
                day_promo += dp_pr
                day_share += dp_sh
                day_clicks += click_pts_day
                day_ugc += dp_ugc
                day_invite += dp_inv
                campaign_earners = c_day_pts > 0
                day_campaign_ids[campaign_earners] = campaign.campaign_id
                day_campaign_names[campaign_earners] = campaign.movie_name
                day_campaign_days[campaign_earners] = local_day + 1

            total_pts[idx] += day_pts_all
            week_pts[idx] += day_pts_all
            month_pts[idx] += day_pts_all

            active_today = (day_pts_all > 0) | logged
            strong_today = (
                (day_pts_all >= 1000.0)
                | (logged & (new_s >= 7))
                | did_ref
                | (dp_quiz >= float(sum(config.quiz_question_pts)))
            )
            n_decayed, n_reactivated = _apply_engagement_transitions(
                seg_a, mult_a, inactive_days_a, idx,
                active_today, strong_today,
                config.engagement_decay_enabled,
            )

            tc_s = float(config.tier_silver_cost)
            tc_g = float(config.tier_gold_cost)
            tc_p = float(config.tier_platinum_cost)
            rate = config.tier_upgrade_rate * sp.tier_rate_mult
            tp_n = total_pts[:n_users]
            upgraded_today = np.zeros(n_users, dtype=bool)
            pts_burned_today = np.zeros(n_users, dtype=np.float32)
            ns = (~upgraded_today) & (tier_a[:n_users] == 0) & (tp_n >= tc_s) & (rng.random(n_users) < rate)
            tier_a[:n_users] = np.where(ns, 1, tier_a[:n_users])
            total_pts[:n_users] -= ns * tc_s
            pts_burned_tier_a[:n_users] += ns * tc_s
            pts_burned_today[:n_users] += ns * tc_s
            upgraded_today |= ns
            sg = (~upgraded_today) & (tier_a[:n_users] == 1) & (tp_n >= tc_g) & (rng.random(n_users) < rate)
            tier_a[:n_users] = np.where(sg, 2, tier_a[:n_users])
            total_pts[:n_users] -= sg * tc_g
            pts_burned_tier_a[:n_users] += sg * tc_g
            pts_burned_today[:n_users] += sg * tc_g
            upgraded_today |= sg
            gp = (~upgraded_today) & (tier_a[:n_users] == 2) & (tp_n >= tc_p) & (rng.random(n_users) < rate)
            tier_a[:n_users] = np.where(gp, 3, tier_a[:n_users])
            total_pts[:n_users] -= gp * tc_p
            pts_burned_tier_a[:n_users] += gp * tc_p
            pts_burned_today[:n_users] += gp * tc_p

            earners = day_pts_all > 0
            if earners.any():
                for pos in np.where(earners)[0]:
                    uid = int(idx[pos])
                    event_rows.append({
                        'user_id': uid,
                        'day': day + 1,
                        'did_login': bool(logged[pos]),
                        'streak_count': int(streak_a[uid]),
                        'pts_login': float(dp_login[pos]),
                        'pts_streak': float(bonus[pos]),
                        'pts_push': float(dp_push[pos]),
                        'pts_trailer': float(day_trailer[pos]),
                        'pts_teaser': float(day_teaser[pos]),
                        'pts_promo': float(day_promo[pos]),
                        'pts_share': float(day_share[pos]),
                        'pts_clicks': float(day_clicks[pos]),
                        'pts_ugc': float(day_ugc[pos]),
                        'pts_ref': float(dp_ref[pos]),
                        'pts_quiz': float(dp_quiz[pos]),
                        'pts_invite_task': float(day_invite[pos]),
                        'pts_day_total': float(day_pts_all[pos]),
                        'cum_pts': float(total_pts[uid]),
                        'tier_after': int(tier_a[uid]),
                        'pts_burned_day': float(pts_burned_today[uid]),
                        'campaign_id': str(day_campaign_ids[pos]),
                        'campaign_name': str(day_campaign_names[pos]),
                        'campaign_day': int(day_campaign_days[pos]),
                    })

            for state in campaign_state.values():
                campaign = state['campaign']
                local_draw_day = day - campaign.start_day + 1
                if not (1 <= local_draw_day <= campaign.duration_days):
                    continue
                prize_days = {_prize_day(prize, campaign.duration_days) for prize in PRIZES}
                if local_draw_day not in prize_days:
                    continue
                state['campaign_tasks_complete'][:n_users] = _campaign_tasks_ready_mask(
                    n_users, config,
                    state['task_trailer_done'], state['task_teaser_done'],
                    state['task_promo_done'], state['invite_task_completed'],
                )
                state['prize_point_snapshots'][local_draw_day] = total_pts[:n_users].copy().astype(np.float64)
                state['prize_ready_snapshots'][local_draw_day] = state['campaign_tasks_complete'][:n_users].copy()

        daily_records.append({
            'day': day + 1,
            'new_users': day_new_users,
            'total_users': n_users,
            'pts_awarded': float(day_pts_all.sum()) if n_active > 0 else 0.0,
            'n_active': n_active,
            'n_decayed': n_decayed,
            'n_reactivated': n_reactivated,
        })

        if (day + 1) % 7 == 0:
            top20 = np.argsort(week_pts[:n_users])[-20:][::-1]
            weekly_lb.append({
                'week': (day + 1) // 7,
                'day_end': day + 1,
                'user_ids': top20.tolist(),
                'points': week_pts[top20].tolist(),
                'segments': [SEG_NAMES[int(seg_a[i])] for i in top20],
                'join_days': join_a[top20].tolist(),
                'gens': gen_a[top20].tolist(),
            })
            week_pts[:n_users] = 0.0

        if (day + 1) % 30 == 0:
            top20 = np.argsort(month_pts[:n_users])[-20:][::-1]
            monthly_lb.append({
                'month': (day + 1) // 30,
                'day_end': day + 1,
                'user_ids': top20.tolist(),
                'points': month_pts[top20].tolist(),
                'segments': [SEG_NAMES[int(seg_a[i])] for i in top20],
                'join_days': join_a[top20].tolist(),
                'gens': gen_a[top20].tolist(),
            })
            month_pts[:n_users] = 0.0

    campaign_user_frames = []
    raffle_frames = []
    campaign_summaries = []
    for state in campaign_state.values():
        campaign = state['campaign']
        active_users = np.where(join_a[:n_users] <= campaign.start_day + campaign.duration_days - 1)[0]
        c_total = (
            state['pts_trailer'][:n_users] + state['pts_teaser'][:n_users]
            + state['pts_promo'][:n_users] + state['pts_share'][:n_users]
            + state['pts_clicks'][:n_users] + state['pts_ugc'][:n_users]
            + state['pts_invite_task'][:n_users]
        )
        state['campaign_tasks_complete'][:n_users] = _campaign_tasks_ready_mask(
            n_users, config,
            state['task_trailer_done'], state['task_teaser_done'],
            state['task_promo_done'], state['invite_task_completed'],
        )
        cdf = pd.DataFrame({
            'user_id': active_users,
            'segment': [SEG_NAMES[int(s)] for s in seg_a[active_users]],
            'seg_id': seg_a[active_users].astype(int),
            'persona': [PERSONA_NAMES[int(p)] for p in persona_a[active_users]],
            'is_gamer': gamer_a[active_users],
            'join_day': join_a[active_users].astype(int),
            'generation': gen_a[active_users].astype(int),
            'inactive_days': inactive_days_a[active_users].astype(int),
            'tier': tier_a[active_users].astype(int),
            'pts_burned_tier': pts_burned_tier_a[active_users].astype(float),
            'total_pts': total_pts[active_users].astype(float),
            'pts_login': pts_login_a[active_users].astype(float),
            'pts_streak': pts_streak_a[active_users].astype(float),
            'pts_push': pts_push_a[active_users].astype(float),
            'pts_ref': pts_ref_a[active_users].astype(float),
            'pts_quiz': pts_quiz_a[active_users].astype(float),
            'pts_trailer': state['pts_trailer'][active_users].astype(float),
            'pts_teaser': state['pts_teaser'][active_users].astype(float),
            'pts_promo': state['pts_promo'][active_users].astype(float),
            'pts_share': state['pts_share'][active_users].astype(float),
            'pts_clicks': state['pts_clicks'][active_users].astype(float),
            'pts_ugc': state['pts_ugc'][active_users].astype(float),
            'pts_invite_task': state['pts_invite_task'][active_users].astype(float),
            'invite_task_completed': state['invite_task_completed'][active_users],
            'task_trailer_done': state['task_trailer_done'][active_users],
            'task_teaser_done': state['task_teaser_done'][active_users],
            'task_promo_done': state['task_promo_done'][active_users],
            'task_share_done': state['task_share_done'][active_users],
            'task_clicks_done': state['task_clicks_done'][active_users],
            'task_ugc_done': state['task_ugc_done'][active_users],
            'campaign_tasks_complete': state['campaign_tasks_complete'][active_users],
            'successful_referrals': successful_referrals_a[active_users].astype(int),
            'campaign_id': campaign.campaign_id,
            'campaign_name': campaign.movie_name,
            'campaign_start_day': campaign.start_day + 1,
            'campaign_end_day': campaign.start_day + campaign.duration_days,
            'campaign_task_points': c_total[active_users].astype(float),
        })
        campaign_user_frames.append(cdf)

        raffle_spent = np.zeros(n_users, dtype=np.float64)
        raffle_rows = []
        for prize in sorted(PRIZES, key=lambda p: _prize_day(p, campaign.duration_days)):
            pid = prize['id']
            thresh = thresholds[pid]
            n_win = n_winners[pid]
            prize_day = _prize_day(prize, campaign.duration_days)
            tp_at_draw = state['prize_point_snapshots'].get(
                prize_day,
                total_pts[:n_users].copy().astype(np.float64),
            )
            ready = state['prize_ready_snapshots'].get(
                prize_day,
                state['campaign_tasks_complete'][:len(tp_at_draw)],
            )
            n_draw_users = len(tp_at_draw)
            tp_work = np.maximum(0.0, tp_at_draw - raffle_spent[:n_draw_users])
            pts_elig_mask = tp_work >= thresh
            elig_mask = pts_elig_mask & ready
            elig_idx = np.where(elig_mask)[0]
            n_elig = int(len(elig_idx))
            if n_elig == 0:
                tickets = np.array([])
                gini_val = 0.0
                total_tix = 0
                act_winners = []
            else:
                tickets = np.minimum(
                    np.floor(tp_work[elig_idx] / thresh),
                    MAX_RAFFLE_TICKETS_PER_PRIZE,
                ).astype(np.float64)
                gini_val = gini_coefficient(tickets)
                total_tix = int(tickets.sum())
                n_draw = min(n_win, n_elig)
                probs = tickets / tickets.sum() if tickets.sum() > 0 else np.ones(n_elig) / n_elig
                winners_local = rng.choice(n_elig, size=n_draw, replace=False, p=probs)
                act_winners = elig_idx[winners_local].tolist()
                for wi in act_winners:
                    raffle_spent[wi] += thresh
            elig_pct = n_elig / max(n_draw_users, 1) * 100
            med_pts = float(np.median(total_pts[:n_users][total_pts[:n_users] > 0])) if (total_pts[:n_users] > 0).any() else 1.0
            avg_day = med_pts / max(campaign.duration_days, 1)
            days_est = thresh / avg_day if avg_day > 0 else 999
            elig_score = min(100.0, elig_pct * 2.0)
            gini_score = 100.0 * (1.0 - gini_val)
            raffle_rows.append({
                'prize': prize['label'],
                'prize_id': pid,
                'tier': prize['tier'],
                'prize_day': prize_day,
                'threshold': thresh,
                'n_winners': n_win,
                'n_eligible': n_elig,
                'n_pts_eligible': int(pts_elig_mask.sum()),
                'n_blocked_by_tasks': max(int(pts_elig_mask.sum()) - n_elig, 0),
                'eligible_pct': round(elig_pct, 1),
                'total_tickets': total_tix,
                'gini': round(gini_val, 3),
                'fairness_score': round(0.5 * elig_score + 0.5 * gini_score, 1),
                'days_to_reach': round(days_est, 1),
                'n_actual_winners': min(n_win, n_elig),
                'campaign_id': campaign.campaign_id,
                'campaign_name': campaign.movie_name,
                'actual_winners_list': act_winners,
            })
        raffle_frames.append(pd.DataFrame(raffle_rows))

        task_counts = cdf[['task_trailer_done', 'task_teaser_done', 'task_promo_done', 'invite_task_completed']].astype(bool).sum(axis=1)
        task_dist = task_counts.value_counts().reindex(range(5), fill_value=0)
        complete = int(cdf['campaign_tasks_complete'].sum())
        campaign_summaries.append({
            'campaign_id': campaign.campaign_id,
            'campaign_name': campaign.movie_name,
            'start_day': campaign.start_day + 1,
            'end_day': campaign.start_day + campaign.duration_days,
            'total_users': int(len(active_users)),
            'seed_users': config.seed_users,
            'referred_users': max(int(len(active_users) - config.seed_users), 0),
            'k_factor': round(max(int(len(active_users) - config.seed_users), 0) / max(config.seed_users, 1), 3),
            'total_points': float(c_total[active_users].sum()),
            'completed_all_tasks': complete,
            'completed_all_tasks_pct': round(complete / max(len(active_users), 1) * 100, 1),
            **{f'completed_{i}_primary_tasks': int(task_dist.loc[i]) for i in range(5)},
        })

    campaign_users_df = pd.concat(campaign_user_frames, ignore_index=True)
    users_df = _aggregate_portfolio_users(campaign_users_df)
    daily_df = pd.DataFrame(daily_records)
    daily_df['cum_pts'] = daily_df['pts_awarded'].cumsum()
    daily_df['cum_users'] = daily_df['total_users']
    raffle_df = pd.concat(raffle_frames, ignore_index=True)
    ref_arr = referrer_a[:n_users].astype('float64')
    ref_arr[ref_arr == -1] = np.nan
    referrer_series = pd.Series(ref_arr, index=np.arange(n_users), name='referrer_id')

    ref_gen_df = users_df.groupby('generation').agg(
        count=('user_id', 'count'),
        avg_pts=('total_pts', 'mean'),
        median_pts=('total_pts', 'median'),
    ).reset_index()
    ref_gen_by_campaign_df = campaign_users_df.groupby(['campaign_id', 'generation']).agg(
        count=('user_id', 'count'),
        avg_pts=('total_pts', 'mean'),
        median_pts=('total_pts', 'median'),
    ).reset_index()
    k_factor = round(total_referrals / max(config.seed_users, 1), 3)
    fairness = {
        'avg_fairness_score': round(float(raffle_df['fairness_score'].mean()), 1),
        'worst_prize': raffle_df.loc[raffle_df['fairness_score'].idxmin(), 'prize'],
        'best_prize': raffle_df.loc[raffle_df['fairness_score'].idxmax(), 'prize'],
        'new_user_lb_pct': _new_user_lb_pct(weekly_lb),
        'total_referrals': total_referrals,
        'k_factor': k_factor,
        'gini_overall': round(gini_coefficient(users_df['total_pts'].to_numpy(dtype=np.float64)), 3),
        'pct_any_eligible': round(
            (users_df['total_pts'] >= min(config.prize_thresholds().values())).sum()
            / max(len(users_df), 1) * 100,
            1,
        ),
    }
    portfolio_config = SimConfig(**{
        **vars(config),
        'campaign_days': horizon_days,
        'seed_users': config.seed_users,
    })
    return dict(
        users_df=users_df,
        campaign_users_df=campaign_users_df,
        daily_df=daily_df,
        raffle_df=raffle_df,
        weekly_lb=weekly_lb,
        monthly_lb=monthly_lb,
        alltime_lb=_portfolio_leaderboard(users_df, horizon_days),
        fairness=fairness,
        ref_gen_df=ref_gen_df,
        ref_gen_by_campaign_df=ref_gen_by_campaign_df,
        events_df=pd.DataFrame(event_rows),
        referrer_series=referrer_series,
        config=portfolio_config,
        n_total=int(n_users),
        k_factor=k_factor,
        campaigns_df=pd.DataFrame(campaign_summaries),
        is_portfolio=True,
    )


# ── Run 3 scenarios in one call ───────────────────────────────
def simulate_all_scenarios(config: SimConfig):
    results = {}
    for sc in ['Pessimistic', 'Realistic', 'Optimistic']:
        # Scenario comparison should use each scenario's own baseline multipliers.
        # The active run may have fine-tuning overrides from the sidebar; keeping
        # that override here would make all three scenarios simulate identically.
        cfg = SimConfig(**{
            **vars(config),
            'scenario': sc,
            'scenario_params_override': None,
        })
        results[sc] = simulate(cfg)
    return results
