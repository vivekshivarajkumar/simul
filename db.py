"""
db.py
Turso/libSQL persistence layer for the Movie Campaign Simulation.

Schema
------
runs            – one row per simulation run (metadata)
users           – one row per user per run
daily_events    – one row per (user, day) where user earned > 0 pts
raffle_entries  – who entered each raffle and whether they won
leaderboard_entries – weekly / monthly / all-time appearances
referral_edges  – directed graph: referrer → referee
"""

import os
import pandas as pd
import libsql
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from simulation import MAX_RAFFLE_TICKETS_PER_PRIZE

DEFAULT_DB = "libsql://simul-viveksrk.aws-ap-south-1.turso.io"
TURSO_AUTH_TOKEN_ENV = "TURSO_AUTH_TOKEN"
DB_BATCH_SIZE = 1_000
load_dotenv(Path(__file__).parent / ".env")


# ── Table DDL ─────────────────────────────────────────────────
_DDL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    label        TEXT,
    scenario     TEXT,
    seed_users   INTEGER,
    campaign_days INTEGER,
    total_users  INTEGER,
    k_factor     REAL,
    created_at   TEXT
);

CREATE TABLE IF NOT EXISTS users (
    run_id       INTEGER,
    user_id      INTEGER,
    segment      TEXT,
    persona      TEXT,
    is_gamer     INTEGER,
    join_day     INTEGER,
    generation   INTEGER,
    referrer_id  INTEGER,   -- NULL for seed users
    total_pts    REAL,
    pts_login    REAL,
    pts_streak   REAL,
    pts_push     REAL,
    pts_trailer  REAL,
    pts_teaser   REAL,
    pts_promo    REAL DEFAULT 0,
    pts_share    REAL,
    pts_clicks   REAL,
    pts_ugc      REAL DEFAULT 0,
    pts_ref      REAL,
    pts_quiz     REAL DEFAULT 0,
    pts_invite_task REAL DEFAULT 0,
    PRIMARY KEY (run_id, user_id)
);

CREATE TABLE IF NOT EXISTS daily_events (
    run_id        INTEGER,
    user_id       INTEGER,
    day           INTEGER,
    did_login     INTEGER,
    streak_count  INTEGER,
    pts_login     REAL,
    pts_streak    REAL,
    pts_push      REAL,
    pts_trailer   REAL,
    pts_teaser    REAL,
    pts_promo     REAL DEFAULT 0,
    pts_share     REAL,
    pts_clicks    REAL,
    pts_ugc       REAL DEFAULT 0,
    pts_ref       REAL,
    pts_quiz      REAL DEFAULT 0,
    pts_invite_task REAL DEFAULT 0,
    pts_day_total REAL,
    cum_pts       REAL,
    tier_after    INTEGER DEFAULT 0,
    pts_burned_day REAL DEFAULT 0,
    PRIMARY KEY (run_id, user_id, day)
);

CREATE TABLE IF NOT EXISTS raffle_entries (
    run_id       INTEGER,
    prize_id     TEXT,
    prize_label  TEXT,
    tier         TEXT,
    threshold    INTEGER,
    user_id      INTEGER,
    tickets      INTEGER,
    won          INTEGER,
    pts_before   REAL,
    pts_after    REAL
);

CREATE TABLE IF NOT EXISTS leaderboard_entries (
    run_id       INTEGER,
    lb_type      TEXT,   -- 'weekly' | 'monthly' | 'alltime'
    period       INTEGER,
    day_end      INTEGER,
    rank_pos     INTEGER,
    user_id      INTEGER,
    points       REAL,
    segment      TEXT
);

CREATE TABLE IF NOT EXISTS referral_edges (
    run_id       INTEGER,
    referrer_id  INTEGER,
    referee_id   INTEGER,
    join_day     INTEGER,
    generation   INTEGER
);

CREATE INDEX IF NOT EXISTS idx_daily_user ON daily_events(run_id, user_id);
CREATE INDEX IF NOT EXISTS idx_daily_day  ON daily_events(run_id, day);
CREATE INDEX IF NOT EXISTS idx_raffle_user ON raffle_entries(run_id, user_id);
CREATE INDEX IF NOT EXISTS idx_lb_user     ON leaderboard_entries(run_id, user_id);
CREATE INDEX IF NOT EXISTS idx_ref_referrer ON referral_edges(run_id, referrer_id);
CREATE INDEX IF NOT EXISTS idx_ref_referee  ON referral_edges(run_id, referee_id);
"""


def _require_auth_token() -> str:
    token = os.getenv(TURSO_AUTH_TOKEN_ENV)
    if not token:
        try:
            import streamlit as st
            token = st.secrets.get(TURSO_AUTH_TOKEN_ENV)
        except Exception:
            token = None
    if not token:
        raise RuntimeError(
            f"{TURSO_AUTH_TOKEN_ENV} is required to connect to Turso. "
            "Set it in your environment or Streamlit secrets before running the app."
        )
    return token


def _execute_script(conn, script: str) -> None:
    for stmt in script.split(";"):
        stmt = stmt.strip()
        if stmt:
            conn.execute(stmt)


def _normalize_value(value):
    if pd.isna(value):
        return None
    if hasattr(value, "item"):
        return value.item()
    return value


def _insert_dataframe(conn, table: str, df: pd.DataFrame, cols: list[str]) -> None:
    if df.empty:
        return
    placeholders = ",".join("?" for _ in cols)
    col_names = ",".join(cols)
    sql = f"INSERT INTO {table} ({col_names}) VALUES ({placeholders})"
    batch = []
    for row in df[cols].itertuples(index=False, name=None):
        batch.append(tuple(_normalize_value(value) for value in row))
        if len(batch) >= DB_BATCH_SIZE:
            conn.executemany(sql, batch)
            batch = []
    if batch:
        conn.executemany(sql, batch)


def _insert_rows(conn, sql: str, rows: list[tuple]) -> None:
    if not rows:
        return
    normalized_rows = [
        tuple(_normalize_value(value) for value in row)
        for row in rows
    ]
    for start in range(0, len(normalized_rows), DB_BATCH_SIZE):
        conn.executemany(sql, normalized_rows[start:start + DB_BATCH_SIZE])


def _read_sql(conn, sql: str, params=()) -> pd.DataFrame:
    cur = conn.execute(sql, params)
    rows = cur.fetchall()
    columns = [col[0] for col in cur.description] if cur.description else []
    return pd.DataFrame(rows, columns=columns)


def _fetchone_dict(conn, sql: str, params=()) -> dict:
    cur = conn.execute(sql, params)
    row = cur.fetchone()
    if row is None:
        return {}
    columns = [col[0] for col in cur.description]
    return {col: row[idx] for idx, col in enumerate(columns)}


def get_connection(db_path: str = DEFAULT_DB, *, init_schema: bool = False):
    if not str(db_path).startswith("libsql://"):
        raise ValueError("Only Turso/libSQL database URLs are supported.")
    conn = libsql.connect(database=db_path, auth_token=_require_auth_token())
    if not init_schema:
        return conn
    _execute_script(conn, _DDL)
    # ── Migrations: add new columns to existing DBs without dropping data ──
    _migrations = [
        "ALTER TABLE daily_events ADD COLUMN pts_quiz REAL DEFAULT 0",
        "ALTER TABLE users        ADD COLUMN pts_quiz REAL DEFAULT 0",
        "ALTER TABLE daily_events ADD COLUMN pts_promo REAL DEFAULT 0",
        "ALTER TABLE users        ADD COLUMN pts_promo REAL DEFAULT 0",
        "ALTER TABLE daily_events ADD COLUMN pts_invite_task REAL DEFAULT 0",
        "ALTER TABLE users        ADD COLUMN pts_invite_task REAL DEFAULT 0",
        "ALTER TABLE daily_events ADD COLUMN pts_ugc REAL DEFAULT 0",
        "ALTER TABLE users        ADD COLUMN pts_ugc REAL DEFAULT 0",
        "ALTER TABLE daily_events ADD COLUMN tier_after INTEGER DEFAULT 0",
        "ALTER TABLE daily_events ADD COLUMN pts_burned_day REAL DEFAULT 0",
    ]
    for stmt in _migrations:
        try:
            conn.execute(stmt)
        except Exception:
            pass   # column already exists — safe to ignore
    conn.commit()
    return conn


# ── Save a full simulation result ─────────────────────────────
_CHILD_TABLES = (
    'referral_edges', 'leaderboard_entries', 'raffle_entries',
    'daily_events', 'users',
)


def clear_all_runs(db_path: str = DEFAULT_DB) -> None:
    """Remove every saved run and related rows."""
    conn = get_connection(db_path, init_schema=True)
    for table in _CHILD_TABLES:
        conn.execute(f"DELETE FROM {table}")
    conn.execute("DELETE FROM runs")
    try:
        conn.execute("DELETE FROM sqlite_sequence WHERE name='runs'")
    except Exception:
        pass
    conn.commit()
    conn.close()


def save_run(
    res: dict,
    label: str = "Run",
    db_path: str = DEFAULT_DB,
    *,
    replace_all: bool = False,
    progress_callback=None,
) -> int:
    """Persist all simulation tables. Returns the new run_id."""
    def _progress(message: str) -> None:
        if progress_callback:
            progress_callback(message)

    if replace_all:
        _progress("Clearing previous Turso run")
        clear_all_runs(db_path)
    conn = get_connection(db_path, init_schema=True)

    cfg  = res['config']

    # ── runs ──────────────────────────────────────────────────
    _progress("Saving run metadata")
    cur = conn.execute(
        "INSERT INTO runs (label, scenario, seed_users, campaign_days, "
        "total_users, k_factor, created_at) VALUES (?,?,?,?,?,?,?) RETURNING run_id",
        (label, cfg.scenario, cfg.seed_users, cfg.campaign_days,
         res['n_total'], res['k_factor'],
         datetime.utcnow().isoformat()),
    )
    run_id = int(cur.fetchone()[0])

    # ── users ─────────────────────────────────────────────────
    udf = res['users_df'].copy()
    udf.insert(0, 'run_id', run_id)
    ref_s = res.get('referrer_series')
    if ref_s is not None:
        udf['referrer_id'] = udf['user_id'].map(ref_s)
    else:
        udf['referrer_id'] = pd.NA
    cols = ['run_id','user_id','segment','persona','is_gamer','join_day',
            'generation','referrer_id','total_pts','pts_login','pts_streak',
            'pts_push','pts_trailer','pts_teaser','pts_promo','pts_share','pts_clicks',
            'pts_ugc','pts_ref','pts_quiz','pts_invite_task']
    # pts_quiz may be absent in older simulation results
    for c in cols:
        if c not in udf.columns:
            udf[c] = 0.0
    _progress(f"Saving {len(udf):,} users")
    _insert_dataframe(conn, 'users', udf, cols)

    # ── daily_events ──────────────────────────────────────────
    _event_cols = [
        'run_id', 'user_id', 'day', 'did_login', 'streak_count',
        'pts_login', 'pts_streak', 'pts_push', 'pts_trailer', 'pts_teaser', 'pts_promo',
        'pts_share', 'pts_clicks', 'pts_ugc', 'pts_ref', 'pts_quiz', 'pts_invite_task',
        'pts_day_total', 'cum_pts', 'tier_after', 'pts_burned_day',
    ]
    edf = res.get('events_df')
    if edf is not None and len(edf) > 0:
        edf = edf.copy()
        edf.insert(0, 'run_id', run_id)
        for col in _event_cols:
            if col not in edf.columns:
                edf[col] = 0
        if edf.duplicated(['run_id', 'user_id', 'day']).any():
            sum_cols = [
                'pts_login', 'pts_streak', 'pts_push', 'pts_trailer', 'pts_teaser', 'pts_promo',
                'pts_share', 'pts_clicks', 'pts_ugc', 'pts_ref', 'pts_quiz', 'pts_invite_task',
                'pts_day_total', 'pts_burned_day',
            ]
            edf = edf.groupby(['run_id', 'user_id', 'day'], as_index=False).agg({
                'did_login': 'max',
                'streak_count': 'max',
                **{col: 'sum' for col in sum_cols},
                'cum_pts': 'max',
                'tier_after': 'max',
            })
        _progress(f"Saving {len(edf):,} daily events")
        _insert_dataframe(conn, 'daily_events', edf, _event_cols)

    # ── raffle_entries ────────────────────────────────────────
    raffle_rows = []
    for _, row in res['raffle_df'].iterrows():
        pid    = row['prize_id']
        thresh = row['threshold']
        elig_mask = udf['total_pts'] >= thresh
        if 'campaign_tasks_complete' in udf.columns:
            elig_mask &= udf['campaign_tasks_complete']
        elig   = udf[elig_mask][['user_id', 'total_pts']].copy()
        if len(elig) > 0:
            elig['tickets'] = (elig['total_pts'] // thresh).clip(upper=MAX_RAFFLE_TICKETS_PER_PRIZE).astype(int)
            winners_set = set(row.get('actual_winners_list', []))
            for _, eu in elig.iterrows():
                uid = int(eu['user_id'])
                won = uid in winners_set
                raffle_rows.append((
                    run_id, pid, row['prize'], row['tier'], thresh,
                    uid, int(eu['tickets']), int(won),
                    float(eu['total_pts']),
                    float(eu['total_pts'] - thresh) if won else float(eu['total_pts']),
                ))
    if raffle_rows:
        _progress(f"Saving {len(raffle_rows):,} raffle entries")
        _insert_rows(
            conn,
            "INSERT INTO raffle_entries VALUES (?,?,?,?,?,?,?,?,?,?)",
            raffle_rows,
        )

    # ── leaderboard_entries ───────────────────────────────────
    lb_rows = []
    for wk in res['weekly_lb']:
        for rank, (uid, pts, seg) in enumerate(
                zip(wk['user_ids'], wk['points'], wk['segments']), 1):
            lb_rows.append((run_id, 'weekly', wk['week'], wk['day_end'],
                            rank, uid, pts, seg))
    for mo in res['monthly_lb']:
        for rank, (uid, pts, seg) in enumerate(
                zip(mo['user_ids'], mo['points'], mo['segments']), 1):
            lb_rows.append((run_id, 'monthly', mo['month'], mo['day_end'],
                            rank, uid, pts, seg))
    at = res['alltime_lb']
    for rank, (uid, pts, seg) in enumerate(
            zip(at['user_ids'], at['points'], at['segments']), 1):
        lb_rows.append((run_id, 'alltime', 1, cfg.campaign_days, rank, uid, pts, seg))
    if lb_rows:
        _progress(f"Saving {len(lb_rows):,} leaderboard entries")
        _insert_rows(
            conn,
            "INSERT INTO leaderboard_entries VALUES (?,?,?,?,?,?,?,?)",
            lb_rows,
        )

    # ── referral_edges ────────────────────────────────────────
    if ref_s is not None:
        edges = []
        users_by_id = res['users_df'].set_index('user_id')
        ref_valid = ref_s.dropna()
        for referee_id, referrer_id in ref_valid.items():
            row = users_by_id.loc[int(referee_id)]
            edges.append((run_id, int(referrer_id), int(referee_id),
                          int(row['join_day']), int(row['generation'])))
        if edges:
            _progress(f"Saving {len(edges):,} referral edges")
            _insert_rows(
                conn,
                "INSERT INTO referral_edges VALUES (?,?,?,?,?)",
                edges,
            )

    _progress("Committing Turso save")
    conn.commit()
    conn.close()
    return run_id


# ── Query helpers ─────────────────────────────────────────────

def list_runs(db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn = get_connection(db_path)
    try:
        df = _read_sql(conn, "SELECT * FROM runs ORDER BY run_id DESC")
    except Exception:
        df = pd.DataFrame()
    finally:
        conn.close()
    return df


def get_user_profile(user_id: int, run_id: int,
                     db_path: str = DEFAULT_DB) -> dict:
    conn = get_connection(db_path)
    row = _fetchone_dict(
        conn,
        "SELECT * FROM users WHERE run_id=? AND user_id=?",
        (run_id, user_id)
    )
    conn.close()
    return row


def get_user_daily_journey(user_id: int, run_id: int,
                           db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn = get_connection(db_path)
    df   = _read_sql(
        conn,
        "SELECT * FROM daily_events WHERE run_id=? AND user_id=? ORDER BY day",
        (run_id, user_id)
    )
    conn.close()
    return df


def get_user_raffles(user_id: int, run_id: int,
                     db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn = get_connection(db_path)
    df   = _read_sql(
        conn,
        "SELECT prize_label, tier, threshold, tickets, won, pts_before, pts_after "
        "FROM raffle_entries WHERE run_id=? AND user_id=? ORDER BY threshold",
        (run_id, user_id)
    )
    conn.close()
    return df


def get_user_leaderboard_history(user_id: int, run_id: int,
                                 db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn = get_connection(db_path)
    df   = _read_sql(
        conn,
        "SELECT lb_type, period, day_end, rank_pos, points "
        "FROM leaderboard_entries WHERE run_id=? AND user_id=? ORDER BY day_end",
        (run_id, user_id)
    )
    conn.close()
    return df


def get_user_referrals(user_id: int, run_id: int,
                       db_path: str = DEFAULT_DB) -> pd.DataFrame:
    """People this user directly referred."""
    conn = get_connection(db_path)
    df   = _read_sql(
        conn,
        "SELECT e.referee_id, e.join_day, e.generation, "
        "       u.segment, u.total_pts "
        "FROM referral_edges e "
        "JOIN users u ON u.run_id=e.run_id AND u.user_id=e.referee_id "
        "WHERE e.run_id=? AND e.referrer_id=? ORDER BY e.join_day",
        (run_id, user_id)
    )
    conn.close()
    return df


def get_referrer_of(user_id: int, run_id: int,
                    db_path: str = DEFAULT_DB) -> dict:
    """Who referred this user (if anyone)."""
    conn = get_connection(db_path)
    row = _fetchone_dict(
        conn,
        "SELECT referrer_id, join_day, generation FROM referral_edges "
        "WHERE run_id=? AND referee_id=?",
        (run_id, user_id),
    )
    conn.close()
    return row


def search_users(run_id: int, query: str = "",
                 segment: str = "All", min_pts: int = 0,
                 db_path: str = DEFAULT_DB) -> pd.DataFrame:
    conn  = get_connection(db_path)
    where = ["run_id=?", "total_pts >= ?"]
    args  = [run_id, min_pts]
    if segment != "All":
        where.append("segment=?")
        args.append(segment)
    if query.strip().lstrip('#').isdigit():
        where.append("user_id=?")
        args.append(int(query.strip().lstrip('#')))
    sql = ("SELECT user_id, segment, persona, join_day, generation, "
           "referrer_id, total_pts FROM users WHERE "
           + " AND ".join(where) + " ORDER BY total_pts DESC LIMIT 200")
    df  = _read_sql(conn, sql, args)
    conn.close()
    return df
