# ============================================================
# COBI - MLS Power Rankings
# Named after Cobi Jones (LA Galaxy 1996-2007, USMNT)
# Based on ZIDANE / MESSI / LOGAN architecture
# ============================================================

import os
import sys
import time
from datetime import date, datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import requests

# ============================================================
# PARAMETERS
# ============================================================

window_game_days = 60    # fixed 60 match days (2026-12): game days are dates
                          # with any MLS match, so 100 ran longer than a
                          # season (more than a full season in the 2000s and
                          # 2023-24); 60 keeps MLS under a season like the
                          # rest of the fleet. MLS has heavy player turnover,
                          # so the ratings should respond to current rosters.
margin_cap       = 4
shootout_margin  = 0.5
home_field_adv   = 0.5
od_off_share     = 0.5  # share of each match's home edge attributed to attack in
                          # the offense/defense split (the rest to defense)
od_goal_cap      = None # optional per-side goal clip for the O/D lean only. MLS is
                          # a single balanced league with no minnow routs, so raw
                          # goals are fine; left as a knob in case a 6-0 distorts.
min_games        = 5    # Threshold for inclusion in final standings.
                          # Set to 5 because fakeronjan WLS ratings are stable enough
                          # by then; legacy 15 nuked the first ~6 weeks of
                          # 1996 (only KC had 15+ games until late June) and
                          # Inter Miami's entire 2020 pre-October.

# WLS: weights affect observation influence, not margin magnitude.
# Margin transform (cap=4) + per-game HCA are applied in prepare_game_data
# upstream - solver just takes the pre-prepped adj_margin_home as input.

# Re-process the most recent N ranking_ids (game-days) on every run so late-
# arriving ESPN data is absorbed. Without this, a cron firing mid-day caches
# that day's snapshot and never re-ranks it even when more games for the
# same day land hours later.
RECOMPUTE_TAIL_DAYS = 7

# ============================================================
# ERA + DATA SOURCE CONFIG
# ============================================================

FIRST_SEASON_YEAR = 1996  # MLS inaugural season

ESPN_BASE = 'https://site.api.espn.com/apis/site/v2/sports/soccer'

# (competition_label, espn_slug, first_year_in_espn, league_match_flag)
ESPN_COMPETITIONS = [
    ('MLS',          'usa.1',                  2002, True),
]

LEAGUE_COMPETITIONS = {'MLS'}  # the only rated competition

# Same-franchise rebrands → consolidate to one canonical name so a team's
# rating is continuous across name changes. Relocations are NOT aliased
# (San Jose → Houston was a move, not a rename - they remain distinct).
# Forward-looking entries cover names that don't currently appear in our
# scrape window (2002+) but would matter if older data is added.
MLS_TEAM_ALIASES = {
    # Chicago franchise (1998+)
    'Chicago Fire':                   'Chicago Fire FC',
    # Columbus franchise (1996+)
    'Columbus Crew SC':               'Columbus Crew',
    # NY/NJ franchise (1996+) - no-ops on current data, future-proofing
    'NY/NJ MetroStars':               'Red Bull New York',
    'MetroStars':                     'Red Bull New York',
    'New York Red Bulls':             'Red Bull New York',
    # Kansas City franchise (1996+)
    'Kansas City Wiz':                'Sporting Kansas City',
    'Kansas City Wizards':            'Sporting Kansas City',
    # Dallas franchise (1996+)
    'Dallas Burn':                    'FC Dallas',
    # LA Galaxy (full name from Wikipedia's standings)
    'Los Angeles Galaxy':             'LA Galaxy',
    # San Jose franchise (1996+)
    'San Jose Clash':                 'San Jose Earthquakes',
    # Montreal franchise (2012+)
    'Montreal Impact':                'CF Montréal',
}


# Mock games (2026-12, the fleet's shortened-season damping): every team-rating solve adds
# RIDGE_LAM mock games per team against an average opponent at a 0 margin, so a team keeps about
# E / (E + RIDGE_LAM) of its rating, E = its recency-weighted games in the window. RIDGE_LAM is 20% of a
# median team's full regular season of evidence in this window (E_full = 11.35 weighted games): a full season
# barely moves, a short one (or the first weeks of a season) is pulled toward average in proportion.
RIDGE_LAM = 2.27


def _with_mock_games(X, y, w, n_cols):
    """Append RIDGE_LAM-weighted rows pulling the first n_cols columns (team ratings) toward 0."""
    R = np.zeros((n_cols, X.shape[1]))
    R[np.arange(n_cols), np.arange(n_cols)] = 1.0
    return np.vstack([X, R]), np.concatenate([y, np.zeros(n_cols)]), np.concatenate([w, np.full(n_cols, RIDGE_LAM)])


def _solve_wls(window_df):
    """
    Homebrew weighted-least-squares fakeronjan WLS solver. Replaces rankit.

    Takes a window df with home_team, away_team, adj_margin_home (the
    HCA + cap pre-applied margin from home perspective), and date_weight.
    Returns DataFrame with columns: name, rating, rank.

    Margin transform + per-game HCA are applied UPSTREAM in
    prepare_game_data (since COBI has soccer-specific quirks like
    shootout-margin handling that need to happen before solver). The
    solver just does WLS on the pre-prepped response variable.
    """
    teams = sorted(set(window_df["home_team"]) | set(window_df["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    X = np.zeros((n_games + 1, n_teams))
    y = np.zeros(n_games + 1)
    w = np.zeros(n_games + 1)

    adj_margin = window_df["adj_margin_home"].to_numpy(dtype=float)
    weights    = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team"].to_numpy()
    away_names = window_df["away_team"].to_numpy()

    for i in range(n_games):
        X[i, team_idx[home_names[i]]] = 1.0
        X[i, team_idx[away_names[i]]] = -1.0

    y[:n_games] = adj_margin
    w[:n_games] = weights

    # Zero-sum constraint via high-weight extra row.
    X[-1, :] = 1.0
    y[-1] = 0.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, n_teams)

    sqrt_w = np.sqrt(w)
    Xw = X * sqrt_w[:, None]
    yw = y * sqrt_w
    r, *_ = np.linalg.lstsq(Xw, yw, rcond=None)

    out = pd.DataFrame({"name": teams, "rating": r})
    out["rank"] = out["rating"].rank(ascending=False, method="min").astype(int)
    return out


def _solve_wls_od(window_df, off_share=0.5, goal_cap=None):
    """
    Offense/defense companion to _solve_wls on the same window. Splits team
    strength into an attacking rating (goals scored vs an average opponent) and
    a defending rating (goals conceded vs an average opponent).

    Each match contributes two goal half-equations, from the home perspective:
        home_O - away_D = home_goals - mu - hfa * off_share
        away_O - home_D = away_goals - mu + hfa * (1 - off_share)
    where mu is the window mean goals per team per match, so attack and defense
    are each centered on zero, and the per-match hfa is split between the two
    sides by off_share.

    Parameter layout: [O_1..O_n, D_1..D_n], pinned by two zero-sum rows. A
    higher rating_o means more goals scored than an average team would; a higher
    rating_d means fewer conceded. A team's net contribution to goal margin is
    rating_o + rating_d.

    The raw O/D level is NOT calibrated here. The caller re-anchors rating_o +
    rating_d to the single-solve rating, so the cap and shootout handling carry
    through; only the attack-vs-defense lean (rating_o - rating_d) comes from
    this solve. goal_cap, when set, clips each side's goals before the fit.
    """
    teams = sorted(set(window_df["home_team"]) | set(window_df["away_team"]))
    team_idx = {t: i for i, t in enumerate(teams)}
    n_teams = len(teams)
    n_games = len(window_df)

    home_goals = window_df["home_score_int"].to_numpy(dtype=float)
    away_goals = window_df["away_score_int"].to_numpy(dtype=float)
    if goal_cap is not None:
        home_goals = np.clip(home_goals, 0, goal_cap)
        away_goals = np.clip(away_goals, 0, goal_cap)
    hfa        = window_df["hfa"].to_numpy(dtype=float)
    weights    = window_df["date_weight"].to_numpy(dtype=float)
    home_names = window_df["home_team"].to_numpy()
    away_names = window_df["away_team"].to_numpy()

    mu = (home_goals.sum() + away_goals.sum()) / (2 * n_games)
    off = float(off_share)
    deff = 1.0 - off

    # 2 rows per match + 2 zero-sum constraint rows.
    X = np.zeros((2 * n_games + 2, 2 * n_teams))
    y = np.zeros(2 * n_games + 2)
    w = np.zeros(2 * n_games + 2)

    for i in range(n_games):
        h = team_idx[home_names[i]]
        a = team_idx[away_names[i]]
        # home_O - away_D = home_goals - mu - hfa*off
        X[2*i,     h]           =  1.0
        X[2*i,     n_teams + a] = -1.0
        y[2*i]                  = home_goals[i] - mu - hfa[i] * off
        w[2*i]                  = weights[i]
        # away_O - home_D = away_goals - mu + hfa*deff
        X[2*i + 1, a]           =  1.0
        X[2*i + 1, n_teams + h] = -1.0
        y[2*i + 1]              = away_goals[i] - mu + hfa[i] * deff
        w[2*i + 1]              = weights[i]

    # Zero-sum on offense, then on defense.
    X[-2, :n_teams] = 1.0
    w[-2] = 1.0e8
    X[-1, n_teams:] = 1.0
    w[-1] = 1.0e8

    X, y, w = _with_mock_games(X, y, w, 2 * n_teams)

    sqrt_w = np.sqrt(w)
    sol, *_ = np.linalg.lstsq(X * sqrt_w[:, None], y * sqrt_w, rcond=None)

    return pd.DataFrame({
        "name":     teams,
        "rating_o": sol[:n_teams],
        "rating_d": sol[n_teams:],
    })


def canonical_team(name):
    if name is None:
        return name
    return MLS_TEAM_ALIASES.get(name, name)


# Shootout-era (1996-1999) regular-season final standings from Wikipedia.
# MLS used a no-draws shootout format then (regulation W = 3 pts, shootout
# W = 1 pt, L = 0). Our gap-fill source folded shootout outcomes into
# regulation results so we can't recover the W vs SOW split from the games
# CSV. Hard-code season-final per-team standings so the Shield winner +
# end-of-season records are era-correct. Verified Pts = 3*W + SOW.
# Keep in sync with generate_data.py.
MLS_EARLY_STANDINGS = {
    (1996, 'Tampa Bay Mutiny'):       {'w': 19, 'sow': 1, 'l': 12, 'gf': 66, 'ga': 51, 'pts': 58},
    (1996, 'D.C. United'):            {'w': 15, 'sow': 1, 'l': 16, 'gf': 62, 'ga': 56, 'pts': 46},
    (1996, 'Red Bull New York'):      {'w': 12, 'sow': 3, 'l': 17, 'gf': 45, 'ga': 47, 'pts': 39},
    (1996, 'Columbus Crew'):          {'w': 11, 'sow': 4, 'l': 17, 'gf': 59, 'ga': 60, 'pts': 37},
    (1996, 'New England Revolution'): {'w':  9, 'sow': 6, 'l': 17, 'gf': 43, 'ga': 56, 'pts': 33},
    (1996, 'LA Galaxy'):              {'w': 15, 'sow': 4, 'l': 13, 'gf': 59, 'ga': 49, 'pts': 49},
    (1996, 'FC Dallas'):              {'w': 12, 'sow': 5, 'l': 15, 'gf': 50, 'ga': 48, 'pts': 41},
    (1996, 'Sporting Kansas City'):   {'w': 12, 'sow': 5, 'l': 15, 'gf': 61, 'ga': 63, 'pts': 41},
    (1996, 'San Jose Earthquakes'):   {'w': 12, 'sow': 3, 'l': 17, 'gf': 50, 'ga': 50, 'pts': 39},
    (1996, 'Colorado Rapids'):        {'w':  9, 'sow': 2, 'l': 21, 'gf': 44, 'ga': 59, 'pts': 29},
    (1997, 'D.C. United'):            {'w': 17, 'sow': 4, 'l': 11, 'gf': 70, 'ga': 53, 'pts': 55},
    (1997, 'Tampa Bay Mutiny'):       {'w': 14, 'sow': 3, 'l': 15, 'gf': 55, 'ga': 60, 'pts': 45},
    (1997, 'Columbus Crew'):          {'w': 12, 'sow': 3, 'l': 17, 'gf': 42, 'ga': 41, 'pts': 39},
    (1997, 'New England Revolution'): {'w': 11, 'sow': 4, 'l': 17, 'gf': 40, 'ga': 53, 'pts': 37},
    (1997, 'Red Bull New York'):      {'w': 11, 'sow': 2, 'l': 19, 'gf': 43, 'ga': 53, 'pts': 35},
    (1997, 'Sporting Kansas City'):   {'w': 14, 'sow': 7, 'l': 11, 'gf': 57, 'ga': 51, 'pts': 49},
    (1997, 'LA Galaxy'):              {'w': 14, 'sow': 2, 'l': 16, 'gf': 55, 'ga': 44, 'pts': 44},
    (1997, 'FC Dallas'):              {'w': 13, 'sow': 3, 'l': 16, 'gf': 55, 'ga': 49, 'pts': 42},
    (1997, 'Colorado Rapids'):        {'w': 12, 'sow': 2, 'l': 18, 'gf': 50, 'ga': 59, 'pts': 38},
    (1997, 'San Jose Earthquakes'):   {'w':  9, 'sow': 3, 'l': 20, 'gf': 55, 'ga': 59, 'pts': 30},
    (1998, 'D.C. United'):            {'w': 17, 'sow': 7, 'l':  8, 'gf': 74, 'ga': 48, 'pts': 58},
    (1998, 'Columbus Crew'):          {'w': 15, 'sow': 0, 'l': 17, 'gf': 67, 'ga': 56, 'pts': 45},
    (1998, 'Red Bull New York'):      {'w': 12, 'sow': 3, 'l': 17, 'gf': 54, 'ga': 63, 'pts': 39},
    (1998, 'Miami Fusion'):           {'w': 10, 'sow': 5, 'l': 17, 'gf': 46, 'ga': 68, 'pts': 35},
    (1998, 'Tampa Bay Mutiny'):       {'w': 11, 'sow': 1, 'l': 20, 'gf': 46, 'ga': 57, 'pts': 34},
    (1998, 'New England Revolution'): {'w':  9, 'sow': 2, 'l': 21, 'gf': 53, 'ga': 66, 'pts': 29},
    (1998, 'LA Galaxy'):              {'w': 22, 'sow': 2, 'l':  8, 'gf': 85, 'ga': 44, 'pts': 68},
    (1998, 'Chicago Fire FC'):        {'w': 18, 'sow': 2, 'l': 12, 'gf': 62, 'ga': 45, 'pts': 56},
    (1998, 'Colorado Rapids'):        {'w': 14, 'sow': 2, 'l': 16, 'gf': 62, 'ga': 69, 'pts': 44},
    (1998, 'FC Dallas'):              {'w': 11, 'sow': 4, 'l': 17, 'gf': 43, 'ga': 59, 'pts': 37},
    (1998, 'San Jose Earthquakes'):   {'w': 10, 'sow': 3, 'l': 19, 'gf': 48, 'ga': 60, 'pts': 33},
    (1998, 'Sporting Kansas City'):   {'w': 10, 'sow': 2, 'l': 20, 'gf': 45, 'ga': 50, 'pts': 32},
    (1999, 'D.C. United'):            {'w': 17, 'sow': 6, 'l':  9, 'gf': 65, 'ga': 43, 'pts': 57},
    (1999, 'Columbus Crew'):          {'w': 13, 'sow': 6, 'l': 13, 'gf': 48, 'ga': 39, 'pts': 45},
    (1999, 'Tampa Bay Mutiny'):       {'w':  9, 'sow': 5, 'l': 18, 'gf': 51, 'ga': 50, 'pts': 32},
    (1999, 'Miami Fusion'):           {'w':  8, 'sow': 5, 'l': 19, 'gf': 42, 'ga': 59, 'pts': 29},
    (1999, 'New England Revolution'): {'w':  7, 'sow': 5, 'l': 20, 'gf': 38, 'ga': 53, 'pts': 26},
    (1999, 'Red Bull New York'):      {'w':  4, 'sow': 3, 'l': 25, 'gf': 32, 'ga': 64, 'pts': 15},
    (1999, 'LA Galaxy'):              {'w': 17, 'sow': 3, 'l': 12, 'gf': 49, 'ga': 29, 'pts': 54},
    (1999, 'FC Dallas'):              {'w': 16, 'sow': 3, 'l': 13, 'gf': 54, 'ga': 35, 'pts': 51},
    (1999, 'Chicago Fire FC'):        {'w': 15, 'sow': 3, 'l': 14, 'gf': 51, 'ga': 36, 'pts': 48},
    (1999, 'Colorado Rapids'):        {'w': 14, 'sow': 6, 'l': 12, 'gf': 38, 'ga': 39, 'pts': 48},
    (1999, 'San Jose Earthquakes'):   {'w':  9, 'sow':10, 'l': 13, 'gf': 48, 'ga': 49, 'pts': 37},
    (1999, 'Sporting Kansas City'):   {'w':  6, 'sow': 2, 'l': 24, 'gf': 33, 'ga': 53, 'pts': 20},
}


_today = date.today()
CURRENT_YEAR = _today.year

# ============================================================
# ESPN FETCH HELPERS
# ============================================================

def espn_fetch_day(slug, day, max_retries=3, sleep=0.3):
    """Pull one day of events from ESPN's scoreboard endpoint.

    Single dates only: since ~2026-09-14 ESPN answers any `dates=A-B` range
    (even two days) with 400 "Failed to get events endpoint." The old
    full-year query failed that way on every run while the cron stayed green,
    so a failure here raises instead of being swallowed.
    """
    url = f"{ESPN_BASE}/{slug}/scoreboard"
    params = {'dates': day.strftime('%Y%m%d')}
    for attempt in range(max_retries):
        try:
            r = requests.get(url, params=params, timeout=30)
            r.raise_for_status()
            time.sleep(sleep)
            return r.json()
        except Exception as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"ESPN {slug} scoreboard fetch failed for {day}: {e}") from e
            time.sleep(2 ** attempt)


# Kickoff (UTC) per ESPN event seen this run, saved to KICKOFF_PATH for
# Daily Matchups (2019+ backfilled from the same scoreboard endpoint).
KICKOFF_PATH = 'mls_kickoffs.csv'
_KICKOFFS = {}


def _note_kickoff(ev):
    raw = ev.get('date') or ''
    if ev.get('id') and raw:
        _KICKOFFS[str(ev['id'])] = pd.Timestamp(raw).tz_convert('UTC').strftime('%Y-%m-%dT%H:%MZ')


def save_kickoffs():
    if not _KICKOFFS:
        return
    new = pd.DataFrame(sorted(_KICKOFFS.items()), columns=['event_id', 'kickoff'])
    old = pd.read_csv(KICKOFF_PATH, dtype=str) if os.path.exists(KICKOFF_PATH) else new.iloc[:0]
    df = pd.concat([old, new], ignore_index=True).drop_duplicates('event_id', keep='last')
    df.sort_values('event_id').to_csv(KICKOFF_PATH, index=False)
    print(f"  {len(new)} kickoffs this run -> {KICKOFF_PATH} ({len(df):,} events)")


def espn_extract_matches(payload, competition_label, league_match_flag):
    """Convert ESPN scoreboard payload into unified match rows."""
    rows = []
    for ev in payload.get('events', []) or []:
        status = (ev.get('status') or {}).get('type', {}) or {}
        if status.get('state') != 'post' or not status.get('completed', False):
            continue

        comps = ev.get('competitions') or []
        if not comps:
            continue
        comp = comps[0]
        teams = comp.get('competitors') or []
        if len(teams) != 2:
            continue

        home = next((t for t in teams if t.get('homeAway') == 'home'), None)
        away = next((t for t in teams if t.get('homeAway') == 'away'), None)
        if not home or not away:
            continue

        try:
            home_score = int(home.get('score', 0) or 0)
            away_score = int(away.get('score', 0) or 0)
        except (TypeError, ValueError):
            continue

        desc = (status.get('description') or '').lower()
        penalties = ('penalt' in desc) or ('shootout' in desc)
        home_pen = away_pen = None
        shootout_winner = None
        if penalties:
            try:
                hp = home.get('shootoutScore')
                ap = away.get('shootoutScore')
                home_pen = int(hp) if hp is not None else None
                away_pen = int(ap) if ap is not None else None
                if home_pen is not None and away_pen is not None:
                    if home_pen > away_pen:
                        shootout_winner = (home.get('team') or {}).get('displayName')
                    elif away_pen > home_pen:
                        shootout_winner = (away.get('team') or {}).get('displayName')
            except (TypeError, ValueError):
                pass
            # ESPN sometimes flags the winner directly via competitor.winner=true
            # even when shootoutScore isn't populated.
            if shootout_winner is None and home_score == away_score:
                hw = home.get('winner')
                aw = away.get('winner')
                if hw is True:
                    shootout_winner = (home.get('team') or {}).get('displayName')
                elif aw is True:
                    shootout_winner = (away.get('team') or {}).get('displayName')

        raw_date = ev.get('date') or comp.get('date') or ''
        _note_kickoff(ev)
        try:
            # ESPN's `date` field is the kickoff in UTC. Naively .date()-ing
            # it puts any 7pm-or-later US-local kickoff on the next UTC day
            # (a 7:30pm PT game = 02:30Z next day, etc.) - which mis-attributes
            # the game and breaks date filtering / standings. All current MLS
            # venues are UTC-4 (Eastern DST) through UTC-7 (Pacific DST), so
            # subtracting 7h before .date() always lands on the correct
            # local schedule day regardless of venue, since MLS only schedules
            # evening kickoffs.
            kickoff_utc = datetime.fromisoformat(raw_date.replace('Z', '+00:00'))
            match_date = (kickoff_utc - timedelta(hours=7)).date()
        except ValueError:
            continue

        venue_obj = comp.get('venue') or {}
        neutral = bool(comp.get('neutralSite', False))

        rows.append({
            'date':            match_date.isoformat(),
            'season':          _season_for_match(competition_label, match_date),
            'competition':     competition_label,
            'league_match':    league_match_flag,
            'home_team':       canonical_team((home.get('team') or {}).get('displayName') or ''),
            'away_team':       canonical_team((away.get('team') or {}).get('displayName') or ''),
            'home_score':      home_score,
            'away_score':      away_score,
            'home_pen':        home_pen,
            'away_pen':        away_pen,
            'penalties':       penalties,
            'shootout_winner': shootout_winner,
            'neutral':         neutral,
            'venue':           venue_obj.get('fullName') or '',
            'event_id':        ev.get('id') or '',
            # ESPN's season slug names the stage: 'regular-season',
            # '<conf>-playoffs---wild-card' / '---round-one' / '---final',
            # 'mls-cup', etc. Ground truth for the RS/playoff split and the
            # bracket round (2019+ backfilled by backfill_stage.py).
            'stage':           (ev.get('season') or {}).get('slug') or '',
        })
    return rows


def espn_extract_fixtures(payload):
    """Scheduled (not yet played) events, for the title-odds simulation's
    remaining schedule. Postponed/canceled events are skipped; ESPN lists
    the rescheduled game as its own event."""
    rows = []
    for ev in payload.get('events', []) or []:
        status = (ev.get('status') or {}).get('type', {}) or {}
        if status.get('state') != 'pre' or status.get('name') != 'STATUS_SCHEDULED':
            continue
        comp = (ev.get('competitions') or [{}])[0]
        teams = comp.get('competitors') or []
        home = next((t for t in teams if t.get('homeAway') == 'home'), None)
        away = next((t for t in teams if t.get('homeAway') == 'away'), None)
        if not home or not away:
            continue
        try:
            kickoff_utc = datetime.fromisoformat((ev.get('date') or '').replace('Z', '+00:00'))
        except ValueError:
            continue
        _note_kickoff(ev)
        rows.append({
            'date':      (kickoff_utc - timedelta(hours=7)).date().isoformat(),
            'home_team': canonical_team((home.get('team') or {}).get('displayName') or ''),
            'away_team': canonical_team((away.get('team') or {}).get('displayName') or ''),
            'stage':     (ev.get('season') or {}).get('slug') or '',
            'event_id':  ev.get('id') or '',
        })
    return rows


def _season_for_match(competition, match_date):
    """Per-match season label. MLS uses calendar year (Feb-Dec)."""
    return str(match_date.year)


# Re-fetch this many days before the latest game already in the database, so
# late score corrections and games ESPN files under a neighboring day still land.
ESPN_REFETCH_DAYS = 14


SCHEDULE_PATH = 'mls_schedule.csv'


def scrape_espn_all(path='all_club_games.csv'):
    """Fetch recent ESPN matches day by day. History lives in the committed
    games file (union_with_existing keeps it), so only the tail is re-queried:
    from ESPN_REFETCH_DAYS before the latest stored game through today.
    Also walks the rest of the calendar year for scheduled fixtures and
    writes them to SCHEDULE_PATH (the title-odds remaining schedule)."""
    all_rows = []
    fixtures = []
    for label, slug, first_year, league_flag in ESPN_COMPETITIONS:
        start = date(first_year, 1, 1)
        if os.path.exists(path):
            prev = pd.read_csv(path, usecols=['date', 'competition'])
            prev = prev[prev['competition'] == label]
            if not prev.empty:
                start = pd.to_datetime(prev['date']).max().date() - timedelta(days=ESPN_REFETCH_DAYS)
        print(f"[ESPN] {label} ({slug}) - {start} to {_today}")
        seen = set()
        d = start
        year_end = date(_today.year, 12, 31)
        while d <= year_end:
            payload = espn_fetch_day(slug, d)
            if d <= _today:
                for row in espn_extract_matches(payload, label, league_flag):
                    if row['event_id'] not in seen:
                        seen.add(row['event_id'])
                        all_rows.append(row)
            for fx in espn_extract_fixtures(payload):
                if fx['event_id'] not in seen:
                    fixtures.append(fx)
            d += timedelta(days=1)
        print(f"  {len(seen)} completed matches, {len(fixtures)} scheduled fixtures")
    fx_df = pd.DataFrame(fixtures, columns=['date', 'home_team', 'away_team', 'stage', 'event_id'])
    fx_df.drop_duplicates('event_id').sort_values('date').to_csv(SCHEDULE_PATH, index=False)
    save_kickoffs()
    return pd.DataFrame(all_rows)


# ============================================================
# HISTORICAL GAP-FILL LOADERS
# ============================================================
# Static CSV produced by the dedicated scraper:
#   - mls_early_historical.csv     (footballcsv 1996-2001)
# Run scrape_mls_early.py separately to refresh; cobi.py just merges it in.

GAPFILL_PATHS = [
    'mls_early_historical.csv',
]


def load_gapfill():
    """Concatenate any present gap-fill CSVs into a single DataFrame.
    Returns an empty DataFrame if none exist."""
    import os
    frames = []
    for p in GAPFILL_PATHS:
        if not os.path.exists(p):
            print(f"  [gapfill] {p} not found - skipping")
            continue
        df = pd.read_csv(p)
        # Canonical names before the merge dedupes on (date, home, away): the
        # stored DB already holds canonical names, so a raw rebrand name here
        # ('Columbus Crew SC', 'Chicago Fire') kept every one of those games twice.
        for c in ('home_team', 'away_team', 'shootout_winner'):
            if c in df.columns:
                df[c] = df[c].map(lambda n: canonical_team(n) if isinstance(n, str) else n)
        print(f"  [gapfill] {p}: {len(df):,} rows")
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def merge_match_sources(espn_df, gapfill_df):
    """Combine ESPN + gap-fill data, dedupe by (date, home_team, away_team)
    keeping the ESPN row when both exist (richer metadata)."""
    if gapfill_df.empty:
        return espn_df.copy()
    if espn_df.empty:
        return gapfill_df.copy()

    espn = espn_df.copy()
    espn['_src_priority'] = 0  # ESPN preferred
    gap = gapfill_df.copy()
    gap['_src_priority'] = 1

    combined = pd.concat([espn, gap], ignore_index=True, sort=False)
    combined = combined.sort_values(['_src_priority'])
    combined = combined.drop_duplicates(
        subset=['date', 'home_team', 'away_team'],
        keep='first',
    )
    combined = combined.drop(columns=['_src_priority']).reset_index(drop=True)
    return combined


def union_with_existing(fresh_df, path='all_club_games.csv'):
    """Treat the committed games file as the persistent database: a run may ADD
    new games or CORRECT existing ones, but must never DELETE games we already
    have just because this run's live fetch came back short.

    Each run only re-fetches the recent tail from ESPN (see scrape_espn_all),
    so this file is the only copy of older history. Without this union, a
    short fetch would shrink the date set, which (a) erases real history and
    (b) desyncs the positional-id ratings cache. Fresh rows win for games present in both (so
    score/metadata corrections still land); DB-only games are preserved.
    """
    if not os.path.exists(path):
        return fresh_df
    prev_df = pd.read_csv(path)
    key = ['date', 'home_team', 'away_team']
    fresh = fresh_df.copy(); fresh['_src_priority'] = 0   # fresh wins on conflict
    prev = prev_df.copy();   prev['_src_priority'] = 1
    combined = pd.concat([fresh, prev], ignore_index=True, sort=False)
    combined = combined.sort_values('_src_priority').drop_duplicates(subset=key, keep='first')
    combined = combined.drop(columns=['_src_priority']).reset_index(drop=True)
    fresh_keys = set(map(tuple, fresh_df[key].astype(str).values))
    preserved = sum(1 for k in map(tuple, prev_df[key].astype(str).values) if k not in fresh_keys)
    if preserved:
        print(f"[db-union] preserved {preserved:,} games already in the database "
              f"outside this run's fetch window")
    return combined


# ============================================================
# RATING PIPELINE
# ============================================================

def date_to_snapshot_season(d):
    """Snapshot season label = calendar year. MLS runs Feb-Dec, fits cleanly."""
    return str(d.year)


def run_pipeline(scrape=True):
    # ---- 1. Load match data ----
    if scrape:
        espn_df = scrape_espn_all()
        print("\n[gapfill] Loading historical CSVs...")
        gap_df = load_gapfill()
        merged = merge_match_sources(espn_df, gap_df)
        merged = union_with_existing(merged, 'all_club_games.csv')
        merged.to_csv('all_club_games.csv', index=False)
        print(f"[merge] {len(merged):,} matches "
              f"(ESPN {len(espn_df):,} + gap {len(gap_df):,}, unioned with existing DB) → all_club_games.csv\n")

    df = pd.read_csv('all_club_games.csv')
    # Patches for known data gaps in the merged source. ESPN sometimes leaves
    # shootout_winner empty even when penalties=True (the 2006 MLS Cup is the
    # canonical example: NE 1-1 Houston, Houston won 4-3 on PKs). Apply
    # known overrides keyed by (date, home_team, away_team).
    SHOOTOUT_OVERRIDES = {
        ('2006-11-12', 'New England Revolution', 'Houston Dynamo FC'): 'Houston Dynamo FC',
    }
    for (d, h, a), sw in SHOOTOUT_OVERRIDES.items():
        mask = (df['date'].astype(str).str[:10] == d) & \
               (df['home_team'] == h) & (df['away_team'] == a)
        if mask.any():
            df.loc[mask, 'shootout_winner'] = sw
            df.loc[mask, 'penalties'] = True

    # Neutral sites ESPN doesn't flag: the MLS is Back bubble (Orlando, 2020),
    # the Canadian clubs' COVID-era "home" matches in other clubs' US
    # stadiums (2020-21), and the pre-2012 MLS Cups at predetermined sites
    # (1997, 2002 and 2011 were in the home side's own stadium). Secondary
    # home venues (Stade Olympique etc.) stay home.
    CANADIAN_HOMES = {'Toronto FC': {'BMO Field'},
                      'Vancouver Whitecaps': {'BC Place'},
                      'CF Montréal': {'Stade Saputo', 'Stade Olympique (Montreal)'}}
    NEUTRAL_FINALS = {('1998-10-24', 'Chicago Fire FC'), ('1999-11-20', 'D.C. United'),
                      ('2000-10-14', 'Chicago Fire FC'), ('2003-11-23', 'Chicago Fire FC'),
                      ('2004-11-14', 'Sporting Kansas City'), ('2005-11-13', 'New England Revolution'),
                      ('2006-11-12', 'New England Revolution'), ('2007-11-18', 'New England Revolution'),
                      ('2008-11-23', 'Red Bull New York'), ('2009-11-22', 'Real Salt Lake'),
                      ('2010-11-21', 'Colorado Rapids')}
    _d = df['date'].astype(str).str[:10]
    _v = df['venue'].fillna('')
    _home_ok = [v in CANADIAN_HOMES.get(canonical_team(h), {v})
                for h, v in zip(df['home_team'], _v)]
    neutral_fix = ((df['season'] == 2020) & (_v == 'ESPN Wide World of Sports Complex')) | \
                  (df['season'].isin([2020, 2021]) & (_v != '') & ~np.array(_home_ok)) | \
                  pd.Series([(d, canonical_team(h)) in NEUTRAL_FINALS
                             for d, h in zip(_d, df['home_team'])], index=df.index)
    df['neutral'] = df['neutral'].fillna(False).astype(bool) | neutral_fix

    # Defensive: drop any non-MLS rows lingering from pre-refactor data so the
    # on-disk CSV ends up MLS-only regardless of whether we re-scraped.
    pre_count = len(df)
    df = df[df['competition'] == 'MLS'].copy()
    # All-Star exhibitions (MLS All-Stars vs Liga MX All-Stars / a European
    # club, 2004-2026) aren't league matches. They formed an isolated pair in
    # the solve, shifting the zero-sum level and taking a slot in the 100-
    # game-day window, and their dates made snapshots where MLS ratings moved
    # with no MLS match played. Match on team name too: ESPN labeled the
    # 2026 game 'regular-season'.
    exhibition = (df['home_team'].astype(str).str.contains('All-Stars') |
                  df['away_team'].astype(str).str.contains('All-Stars'))
    if 'stage' in df.columns:
        exhibition |= df['stage'].fillna('').eq('all-star-game')
    df = df[~exhibition].copy()
    # Apply same-franchise alias map so rebrands (Chicago Fire → Chicago Fire
    # FC, Columbus Crew SC → Columbus Crew) become one continuous team in the
    # ratings. Both load-time AND scrape-time normalize, so the on-disk CSV
    # converges to canonical names.
    pre_home = df['home_team'].copy()
    df['home_team'] = df['home_team'].map(lambda n: canonical_team(n))
    df['away_team'] = df['away_team'].map(lambda n: canonical_team(n))
    n_renamed = (pre_home != df['home_team']).sum()
    # A game stored under two spellings of a club collapses once names are
    # canonical: keep one row per (date, home, away).
    df = df.drop_duplicates(subset=['date', 'home_team', 'away_team'], keep='first')
    if len(df) != pre_count or n_renamed > 0:
        if len(df) != pre_count:
            print(f"  filtered {pre_count - len(df):,} non-MLS, exhibition or duplicate rows from on-disk data")
        if n_renamed > 0:
            print(f"  normalized {n_renamed:,} home_team names via MLS_TEAM_ALIASES")
        df.to_csv('all_club_games.csv', index=False)
    df['date'] = pd.to_datetime(df['date'])
    df.sort_values('date', inplace=True, kind='stable')
    df.reset_index(drop=True, inplace=True)

    # Drop any malformed rows
    df = df.dropna(subset=['home_score', 'away_score', 'home_team', 'away_team']).copy()
    df['home_score_int'] = df['home_score'].astype(int)
    df['away_score_int'] = df['away_score'].astype(int)

    print(f"Loaded {len(df):,} matches, {df['date'].min().date()} → {df['date'].max().date()}")

    # ---- 2. Margins (incl. shootout treatment) ----
    df['raw_margin_home'] = df['home_score_int'] - df['away_score_int']
    df['margin_home'] = df['raw_margin_home'].astype(float)

    shootout_mask = df['shootout_winner'].notna() & (df['raw_margin_home'] == 0)
    df.loc[shootout_mask & (df['shootout_winner'] == df['home_team']), 'margin_home'] =  shootout_margin
    df.loc[shootout_mask & (df['shootout_winner'] == df['away_team']), 'margin_home'] = -shootout_margin

    df['margin_home'] = df['margin_home'].clip(-margin_cap, margin_cap)

    df['hfa'] = np.where(df['neutral'].fillna(False).astype(bool), 0.0, home_field_adv)
    df['adj_margin_home'] = df['margin_home'] - df['hfa']

    # ---- 3. Result flags + last_match strings ----
    df['home_win'] = np.where(df['raw_margin_home'] > 0, 1.0,
                       np.where(df['raw_margin_home'] == 0, 0.5, 0.0))
    df.loc[shootout_mask & (df['shootout_winner'] == df['home_team']), 'home_win'] = 1.0
    df.loc[shootout_mask & (df['shootout_winner'] == df['away_team']), 'home_win'] = 0.0
    df['away_win'] = 1.0 - df['home_win']

    def _flag(w):
        if w == 1.0: return 'W'
        if w == 0.0: return 'L'
        return 'D'

    df['home_result_flag'] = df['home_win'].map(_flag)
    df['away_result_flag'] = df['away_win'].map(_flag)

    df['home_last_match'] = (
        df['home_result_flag'] + ' ' +
        df['home_score_int'].map(str) + '-' + df['away_score_int'].map(str) +
        ' vs. ' + df['away_team'] +
        ' (' + df['competition'] + ')'
    )
    df['away_last_match'] = (
        df['away_result_flag'] + ' ' +
        df['away_score_int'].map(str) + '-' + df['home_score_int'].map(str) +
        ' @ ' + df['home_team'] +
        ' (' + df['competition'] + ')'
    )

    lastmatch_home = df[['date', 'home_team', 'home_last_match']].copy()
    lastmatch_home.columns = ['date', 'name', 'last_match']
    lastmatch_away = df[['date', 'away_team', 'away_last_match']].copy()
    lastmatch_away.columns = ['date', 'name', 'last_match']
    lastmatch_df = pd.concat([lastmatch_home, lastmatch_away]).reset_index(drop=True)
    lastmatch_df['date'] = pd.to_datetime(lastmatch_df['date'])
    # Snapshot season label (calendar year string) - matches the snapshot's
    # `season` column so the downstream merge_asof can scope carry-forward to
    # within the same calendar year. Without this, a team's Dec 2024 match
    # would still show as their last_match in Mar 2025 snapshots.
    lastmatch_df['season'] = lastmatch_df['date'].dt.year.astype(str)

    # ---- 4. Snapshot season + grouped_date_id ----
    df['snapshot_season']  = df['date'].apply(date_to_snapshot_season)
    df['grouped_date_id']  = df.groupby('date').ngroup() + 1

    # ---- 5. Rated-team set per calendar year ----
    # MLS-only universe - every game is rated-vs-rated by construction.
    league_games = df[df['competition'].isin(LEAGUE_COMPETITIONS)]
    df['_rated'] = True
    print(f"  {len(df):,} MLS games (all rated-vs-rated)")

    # ---- 6. Rolling fakeronjan WLS rating loop ----
    print("\nRunning rolling fakeronjan WLS ratings...")
    max_date_id = int(df['grouped_date_id'].max())

    try:
        cobi_df = pd.read_csv('cobi_ratings.csv.gz')
    except FileNotFoundError:
        cobi_df = None
        print("No existing ratings - running full history from scratch.")

    # Cache-validity guard: ranking_id is positional (groupby('date').ngroup()+1),
    # so when the scraped game-date set changes size (e.g. a historical date drops
    # out), every later date's id shifts and the cache silently desyncs from real
    # dates - the skip logic then stops emitting new game-days and ratings freeze.
    # Verify the cached id->date mapping still matches current games; on any
    # mismatch, discard the cache and rebuild from scratch.
    if cobi_df is not None:
        cur_id_date = (df.drop_duplicates('grouped_date_id')
                         .set_index('grouped_date_id')['date']
                         .dt.strftime('%Y-%m-%d').to_dict())
        cache_id_date = (cobi_df.drop_duplicates('ranking_id')
                           .set_index('ranking_id')['ranking_date']
                           .astype(str).str.slice(0, 10).to_dict())
        mismatches = sum(1 for rid, d in cache_id_date.items()
                         if cur_id_date.get(rid) != d)
        if mismatches:
            print(f"  cache desynced from current game dates "
                  f"({mismatches:,} ranking_id<->date mismatches) - full rebuild from scratch")
            cobi_df = None

    if cobi_df is None:
        cobi_df = pd.DataFrame(columns=[
            'ranking_id', 'ranking_date', 'season', 'name', 'rating', 'rank', 'games_played'
        ])
        max_ranked = -1
        min_ranked = -1
    else:
        all_ids = sorted(cobi_df['ranking_id'].unique())
        if len(all_ids) > RECOMPUTE_TAIL_DAYS:
            tail_threshold = all_ids[-RECOMPUTE_TAIL_DAYS]
            n_dropped = int((cobi_df['ranking_id'] >= tail_threshold).sum())
            cobi_df = cobi_df[cobi_df['ranking_id'] < tail_threshold].copy()
            print(f"  Re-processing tail {RECOMPUTE_TAIL_DAYS} game-days "
                  f"({n_dropped:,} rows dropped from cache for late-arriving-data refresh)")
        max_ranked = int(cobi_df['ranking_id'].max()) if not cobi_df.empty else -1
        min_ranked = int(cobi_df['ranking_id'].min()) if not cobi_df.empty else -1
        if max_ranked >= 0:
            print(f"Existing ratings: ranking_ids {min_ranked} → {max_ranked}")

    last_printed_ym = None

    for i in range(1, max_date_id + 1):
        if min_ranked <= i <= max_ranked:
            continue

        current_date = df.loc[df['grouped_date_id'] == i, 'date'].max()

        working = df.loc[
            (df['grouped_date_id'] >= i - window_game_days + 1) &
            (df['grouped_date_id'] <= i) &
            (df['_rated'])
        ].copy()

        if len(working) < 10:
            continue

        working['game_days_ago'] = i - working['grouped_date_id']
        working['date_weight']   = 1 - (working['game_days_ago'] / window_game_days)

        # KEEP draws: a draw between mismatched teams is signal. The old
        # `adj_margin_home != 0` filter was a vestigial rankit-port carryover
        # that silently dropped neutral-site regulation draws (neutral -> hfa=0
        # -> adj_margin_home == 0). Negligible for MLS (~no neutral games), but
        # it was the same bug that broke MESSI on neutral WC draws.
        # Removed 2026-06-18.
        if len(working) < 10:
            continue

        ym = current_date.strftime('%Y-%m')
        if ym != last_printed_ym:
            pct = round(100 * i / max_date_id)
            print(f"  Ratings: {current_date.strftime('%B %Y')} ({pct}%)")
            last_printed_ym = ym

        try:
            ranked = _solve_wls(working)

            if ranked['rating'].isna().any() or np.isinf(ranked['rating']).any():
                continue

            # Offense/defense split on the same window, re-anchored so that
            # rating_o + rating_d == the solved rating. delta is per team:
            # adding it to both sides keeps the attack-vs-defense lean
            # (rating_o - rating_d) while pinning the level to the rating, so
            # the cap / shootout treatment flows through. sum(delta) = 0, so
            # both vectors stay zero-sum.
            ranked_od = _solve_wls_od(working, off_share=od_off_share, goal_cap=od_goal_cap)
            ranked = ranked.merge(ranked_od, on='name', how='left')
            delta = (ranked['rating'] - ranked['rating_o'] - ranked['rating_d']) / 2.0
            ranked['rating_o'] = ranked['rating_o'] + delta
            ranked['rating_d'] = ranked['rating_d'] + delta
            ranked['rank_o'] = ranked['rating_o'].rank(ascending=False, method='min').astype(int)
            ranked['rank_d'] = ranked['rating_d'].rank(ascending=False, method='min').astype(int)

            ranked['ranking_id']   = i
            ranked['ranking_date'] = current_date.date()
            ranked['season']       = date_to_snapshot_season(current_date)

            home_gp = working.groupby('home_team').size().reset_index(name='gp_home')
            away_gp = working.groupby('away_team').size().reset_index(name='gp_away')
            home_gp.columns = ['name', 'gp_home']
            away_gp.columns = ['name', 'gp_away']
            gp = pd.merge(home_gp, away_gp, on='name', how='outer').fillna(0)
            gp['games_played'] = (gp['gp_home'] + gp['gp_away']).astype(int)
            ranked = pd.merge(ranked, gp[['name', 'games_played']], on='name', how='left')
            ranked['games_played'] = ranked['games_played'].fillna(0).astype(int)

            cobi_df = pd.concat([cobi_df, ranked], axis=0, sort=False).reset_index(drop=True)
        except Exception as e:
            print(f"  [skip] date_id {i}: {e}")
            continue

    cobi_df.sort_values(['ranking_id', 'name'], inplace=True)
    cobi_df.drop_duplicates(keep='first', inplace=True)
    cobi_df['ranking_date'] = pd.to_datetime(cobi_df['ranking_date']).dt.date
    cobi_df.to_csv('cobi_ratings.csv.gz', index=False, compression='gzip')
    print(f"cobi_ratings.csv.gz saved ({len(cobi_df):,} rows)")

    # ---- 7. Standings ----
    print("\nComputing standings...")
    home_view = df[['season', 'competition', 'home_team', 'away_team',
                    'home_score_int', 'away_score_int', 'home_win']].copy()
    home_view.columns = ['season', 'competition', 'team', 'opponent', 'gf', 'ga', 'result']
    away_view = df[['season', 'competition', 'away_team', 'home_team',
                    'away_score_int', 'home_score_int', 'away_win']].copy()
    away_view.columns = ['season', 'competition', 'team', 'opponent', 'gf', 'ga', 'result']
    team_view = pd.concat([home_view, away_view], ignore_index=True)
    team_view['w'] = (team_view['result'] == 1.0 ).astype(int)
    team_view['d'] = (team_view['result'] == 0.5).astype(int)
    team_view['l'] = (team_view['result'] == 0.0 ).astype(int)

    standings = (
        team_view.groupby(['season', 'competition', 'team'])
        .agg(gp=('gf', 'count'), w=('w', 'sum'), d=('d', 'sum'),
             l=('l', 'sum'), gf=('gf', 'sum'), ga=('ga', 'sum'))
        .reset_index()
    )
    standings['gd']  = standings['gf'] - standings['ga']
    standings['pts'] = standings['w'] * 3 + standings['d']
    standings = standings.sort_values(
        ['season', 'competition', 'pts', 'gd', 'gf'],
        ascending=[True, True, False, False, False]
    )
    standings.to_csv('cobi_standings.csv', index=False)
    print(f"cobi_standings.csv saved ({len(standings):,} rows)")

    # ---- 7b. TROPHY DETECTION ----
    # MLS Cup: single game, played Nov-Dec. Last MLS match of each calendar
    # year IS MLS Cup. The current year crowns only once ESPN's 'mls-cup'
    # final is in and no MLS fixtures remain.
    print("\nDetecting trophies...")
    trophy_records = []  # rows of {year, team, honor}

    # No more MLS_CUP_OVERRIDES - 1996 + 2001 finals are now in
    # mls_early_historical.csv, and 2006's shootout_winner is patched at
    # CSV-load time via SHOOTOUT_OVERRIDES above.

    def _winner_loser_single(game):
        """Return (winner, loser) from a single-game final, honoring shootouts."""
        if game['home_score'] > game['away_score']:
            return game['home_team'], game['away_team']
        if game['away_score'] > game['home_score']:
            return game['away_team'], game['home_team']
        sw = game.get('shootout_winner')
        if pd.notna(sw) and sw:
            return sw, (game['away_team'] if sw == game['home_team'] else game['home_team'])
        return None, None

    mls_df = df[df['competition'] == 'MLS']
    if not mls_df.empty:
        today = date.today()
        current_year = today.year
        for y, g in mls_df.groupby(mls_df['date'].dt.year):
            g = g.sort_values('date')
            last = g.iloc[-1]
            # In-progress gate applies ONLY to the current calendar year. For
            # prior calendar years the last MLS game of the year IS the Cup
            # final - no gate needed.
            if int(y) == current_year:
                # Structural check: crown only once the final itself has been
                # played. ESPN labels every MLS Cup final 'mls-cup' (2019+),
                # and ESPN can't list any MLS fixtures still to play. A date
                # gate (7 days after the last game) held the 2026 champion
                # back for a week; "last game of the year" alone crowned a
                # regular-season winner off Decision Day.
                if str(last.get('stage') or '') != 'mls-cup':
                    continue
                if os.path.exists(SCHEDULE_PATH) and not pd.read_csv(SCHEDULE_PATH).empty:
                    continue
            champ, ru = _winner_loser_single(last)
            if champ is None:
                continue
            trophy_records.append({'year': str(y), 'team': champ, 'honor': 'MLS Cup Champion'})
            trophy_records.append({'year': str(y), 'team': ru,    'honor': 'MLS Cup Runner-Up'})

    # Supporters' Shield: best regular-season point total. Decision Day =
    # the last date in Sept-Nov with >= 6 MLS games (the simultaneous
    # final-weekend pattern); anything after is playoffs. Gated 7 days
    # past Decision Day so an in-progress final weekend doesn't crown early.
    #
    # 1996-1999: Shield winner is derived from MLS_EARLY_STANDINGS (Wikipedia
    # season totals) since our gap-fill source doesn't preserve the SOW
    # signal needed for era-accurate pts.
    def _regular_season_end_date(season_games, is_current_year):
        """Return the date of Decision Day (regular-season finale) or None.

        Returns None for in-progress seasons (no Sept-Nov games yet, or no
        late-season big-day cluster). Previously fell back to "max date in
        the year" which falsely crowned a Shield winner mid-May for the
        current in-progress season.
        """
        if season_games.empty:
            return None
        # Decision Day must be in the Sept-Nov window. No fall-back to other
        # months - that would crown an in-progress season as if it ended.
        # Where ESPN stage labels exist, only regular-season games can be
        # Decision Day: 2026 had six Round One playoff matches on 11/28, which
        # read as a later "Decision Day" and blocked the Shield.
        cand = season_games
        if 'stage' in cand.columns and (cand['stage'] == 'regular-season').any():
            cand = cand[cand['stage'] == 'regular-season']
        late = cand[
            (cand['date'].dt.month >= 9) &
            (cand['date'].dt.month <= 11)
        ]
        if late.empty:
            return None
        daily = late.groupby(late['date'].dt.date).size()
        big_days = daily[daily >= 6]
        if big_days.empty:
            return None
        ds_date = big_days.index.max()
        # MLS also bunches every team into one "full round" day well before
        # the real finale (makeup rounds after int'l breaks, etc - e.g. 2025
        # had >=6-game days on 9/13, 9/20, 9/27 and 10/4 before the real
        # Decision Day on 10/18). The >= 6-games-in-a-day + 7-day-gate combo
        # above can't tell "latest full round we've seen because the season
        # is over" from "latest full round we've seen because the next one
        # hasn't happened/been scraped yet." The real Decision Day is the one
        # day every club converges on the SAME season game count - checked
        # here only for the current in-progress season (past seasons already
        # resolve correctly and 2020's COVID-shortened schedule never
        # converges, so don't gate on this retroactively).
        if is_current_year:
            # Ground truth first: ESPN still lists regular-season fixtures, so
            # the season isn't over. The convergence check below alone passed
            # mid-season 2026 (every team at 25-27 games after a full round).
            if os.path.exists(SCHEDULE_PATH):
                fx = pd.read_csv(SCHEDULE_PATH)
                if (fx['stage'] == 'regular-season').any():
                    return None
            reg = season_games[season_games['date'].dt.date <= ds_date]
            counts = pd.concat([reg['home_team'], reg['away_team']]).value_counts()
            active = counts[counts >= 10]
            if len(active) > 1 and (active.max() - active.min()) > 2:
                return None
        return ds_date

    def _points(row, team):
        """3 for win (incl. shootout), 1 for draw, 0 for loss."""
        h, a = row['home_team'], row['away_team']
        hs, as_ = row['home_score'], row['away_score']
        if hs > as_:
            return 3 if team == h else 0
        if as_ > hs:
            return 3 if team == a else 0
        sw = row.get('shootout_winner')
        if pd.notna(sw) and sw:
            return 3 if sw == team else 0
        return 1

    if not mls_df.empty:
        for y, g in mls_df.groupby(mls_df['date'].dt.year):
            year_int = int(y)
            # Shootout era: derive Shield from static Wikipedia standings.
            era_rows = [(t, s) for (yr, t), s in MLS_EARLY_STANDINGS.items() if yr == year_int]
            if era_rows:
                # Tiebreakers: pts → total wins (reg + SOW) → GD → GF
                era_rows.sort(key=lambda kv: (kv[1]['pts'], kv[1]['w'] + kv[1]['sow'],
                                              kv[1]['gf'] - kv[1]['ga'], kv[1]['gf']),
                              reverse=True)
                champ, _ = era_rows[0]
                ru,    _ = era_rows[1]
                trophy_records.append({'year': str(y), 'team': champ, 'honor': "Supporters Shield Champion"})
                trophy_records.append({'year': str(y), 'team': ru,    'honor': "Supporters Shield Runner-Up"})
                continue
            # Pre-2019 seasons with stage labels (footballcsv 1996-2001, ESPN
            # slugs 2002-2018): the labels say which games are regular season.
            # The >= 6-games heuristic below missed or misread the finale in
            # most of 2001-2018 (no Shield for 2001-04/07/08, and 2013 cut
            # short before the Red Bulls passed Sporting KC).
            import title_odds
            stg = g['stage'].fillna('') if 'stage' in g.columns else pd.Series('', index=g.index)
            if year_int < title_odds.FIRST_SEASON and (stg != '').all():
                po = title_odds.legacy_playoff_flags(list(stg), list(g['date']))
                reg = g[(stg.map(title_odds.legacy_phase) == 'regular').to_numpy() & ~np.array(po)]
            else:
                ds_date = _regular_season_end_date(g, year_int == current_year)
                if ds_date is None:
                    continue
                if (date.today() - ds_date).days < 7:
                    continue
                reg = g[g['date'].dt.date <= ds_date]
            if reg.empty:
                continue
            # Per-team running totals: points, wins, goal differential, goals for.
            # MLS Shield tiebreakers: pts → wins → GD → GF.
            stats = {}  # team → [pts, wins, gd, gf]
            for _, r in reg.iterrows():
                h, a, hs, as_ = r['home_team'], r['away_team'], r['home_score'], r['away_score']
                sw = r.get('shootout_winner')
                for team, gf, ga in ((h, hs, as_), (a, as_, hs)):
                    s = stats.setdefault(team, [0, 0, 0, 0])
                    s[2] += gf - ga
                    s[3] += gf
                    if gf > ga:
                        s[0] += 3; s[1] += 1
                    elif gf < ga:
                        pass
                    elif pd.notna(sw) and sw == team:
                        s[0] += 3; s[1] += 1
                    elif pd.notna(sw) and sw:
                        pass
                    else:
                        s[0] += 1
            if year_int <= 2004:
                # 2000-2004 order: pts -> head-to-head pts among the tied
                # clubs -> GD -> GF (wins weren't a tiebreaker). 2000 KC over
                # Chicago on GD and 2004 Columbus over KC on GF, both with
                # the season series level.
                def _h2h(team):
                    tied = {t for t, v in stats.items() if v[0] == stats[team][0]}
                    pts = 0
                    for _, r in reg.iterrows():
                        h, a = r['home_team'], r['away_team']
                        if team not in (h, a) or not ({h, a} - {team}) <= tied:
                            continue
                        us, them = (r['home_score'], r['away_score']) if team == h else (r['away_score'], r['home_score'])
                        pts += 3 if us > them else 1 if us == them else 0
                    return pts
                key = lambda kv: (kv[1][0], _h2h(kv[0]), kv[1][2], kv[1][3])
            else:
                key = lambda kv: (kv[1][0], kv[1][1], kv[1][2], kv[1][3])
            ranked = sorted(stats.items(), key=key, reverse=True)
            if len(ranked) < 2:
                continue
            champ, _ = ranked[0]
            ru,    _ = ranked[1]
            trophy_records.append({'year': str(y), 'team': champ, 'honor': "Supporters Shield Champion"})
            trophy_records.append({'year': str(y), 'team': ru,    'honor': "Supporters Shield Runner-Up"})

    trophy_df = pd.DataFrame(trophy_records) if trophy_records else \
                pd.DataFrame(columns=['year', 'team', 'honor'])
    trophy_df.to_csv('cobi_trophies.csv', index=False)
    print(f"cobi_trophies.csv saved ({len(trophy_df):,} rows)")
    if not trophy_df.empty:
        # Quick summary by honor
        print(trophy_df[trophy_df['honor'].str.endswith('Champion')]
              .groupby('honor').size().sort_index().to_string())

    # ---- 8. Final output ----
    print("\nBuilding final output...")
    final_df = cobi_df.copy()
    final_df.rename(columns={'ranking_date': 'date'}, inplace=True)
    final_df['date'] = pd.to_datetime(final_df['date'])

    latest_id = final_df['ranking_id'].max()
    final_df['most_recent'] = np.where(final_df['ranking_id'] == latest_id, 1, 0)

    # Last match string via merge_asof - scoped by (name, season) so a team's
    # last_match resets to empty at the start of each new calendar year.
    # Cast both date columns to datetime64[ns] explicitly: newer pandas
    # picks resolution per-source (sometimes [s], sometimes [us]) and
    # merge_asof refuses mismatched resolutions even though both are dt64.
    final_df['season'] = final_df['season'].astype(str)
    final_df['date']   = pd.to_datetime(final_df['date']).astype('datetime64[ns]')
    # Normalize the 'name' merge_asof key too: on a full rebuild cobi_df is
    # seeded from an empty pd.DataFrame(columns=[...]) (object dtype), so concat
    # downcasts 'name' to object, while lastmatch's 'name' is str (read_csv under
    # pandas-3 infer_string). merge_asof requires matching 'by' keys.
    final_df['name'] = final_df['name'].astype(str)
    lastmatch_sorted = lastmatch_df.sort_values('date').copy()
    lastmatch_sorted['season'] = lastmatch_sorted['season'].astype(str)
    lastmatch_sorted['name']   = lastmatch_sorted['name'].astype(str)
    lastmatch_sorted['date']   = pd.to_datetime(lastmatch_sorted['date']).astype('datetime64[ns]')
    final_df = final_df.sort_values('date')
    final_df = pd.merge_asof(
        final_df, lastmatch_sorted.rename(columns={'date': 'match_date'}),
        left_on='date', right_on='match_date',
        by=['name', 'season'], direction='backward'
    )
    final_df['last_match']      = final_df['last_match'].fillna('')
    final_df['last_match_date'] = final_df['match_date'].dt.date
    final_df.drop(columns=['match_date'], inplace=True)
    final_df['date'] = final_df['date'].dt.date
    final_df['is_game_day'] = np.where(final_df['date'] == final_df['last_match_date'], 1, 0)
    final_df.rename(columns={'name': 'team'}, inplace=True)

    # Honor columns ('Champion'/'Runner-Up'/'').
    HONOR_COLS = {
        'MLS Cup':           'mls_cup_finish',
        'Supporters Shield': 'supporters_shield_finish',
    }
    for honor_label, col in HONOR_COLS.items():
        sub = trophy_df[trophy_df['honor'].str.startswith(honor_label)].copy()
        if sub.empty:
            final_df[col] = ''
            continue
        sub[col] = sub['honor'].str.replace(f'{honor_label} ', '', regex=False)
        sub = sub[['year', 'team', col]].rename(columns={'year': 'season'})
        final_df = pd.merge(final_df, sub, on=['season', 'team'], how='left')
        final_df[col] = final_df[col].fillna('')

    # A club is listed for a season only if it plays in that season (a game in
    # the games file or a fixture on the schedule). Without this, a club on
    # hiatus keeps a rating from older games still inside the window: San Jose
    # showed up in 2006, the year the franchise moved to Houston, at 0-0-0.
    # A season with no games or fixtures yet is left alone.
    _active = (set(zip(df['season'].astype(str), df['home_team'])) |
               set(zip(df['season'].astype(str), df['away_team'])))
    if os.path.exists(SCHEDULE_PATH):
        _sch = pd.read_csv(SCHEDULE_PATH, parse_dates=['date'])
        _sch_season = _sch['date'].map(date_to_snapshot_season)
        _active |= (set(zip(_sch_season, _sch['home_team'])) |
                    set(zip(_sch_season, _sch['away_team'])))
    _seasons_live = {s for s, _ in _active}
    _keep = np.array([(s not in _seasons_live) or ((s, t) in _active)
                      for s, t in zip(final_df['season'], final_df['team'])], dtype=bool)
    if (~_keep).any():
        _gone = final_df.loc[~_keep].groupby(['season', 'team']).size()
        print(f"  Dropped {int((~_keep).sum())} rows for clubs with no games that season: "
              + ', '.join(f"{t} {s}" for s, t in _gone.index))
    final_df = final_df[_keep]

    final_df = final_df[[
        'ranking_id', 'date', 'season', 'team',
        'rating', 'rank', 'games_played',
        'rating_o', 'rank_o', 'rating_d', 'rank_d',
        'last_match_date', 'last_match', 'is_game_day', 'most_recent',
        'mls_cup_finish', 'supporters_shield_finish',
    ]]
    final_df.sort_values(['ranking_id', 'rank'], inplace=True)
    final_df.drop_duplicates(keep='first', inplace=True)
    final_df = final_df[final_df['games_played'] >= min_games]
    # Ranks count only the clubs listed on that date (O/D ranks too, so a
    # dropped club never holds a slot).
    for _col, _rk in (('rating', 'rank'), ('rating_o', 'rank_o'), ('rating_d', 'rank_d')):
        final_df[_rk] = (
            final_df.groupby('ranking_id')[_col]
            .rank(ascending=False, method='min')
            .astype(int)
        )
    final_df.to_csv('cobi_ratings_final.csv', index=False)
    print(f"cobi_ratings_final.csv saved ({len(final_df):,} rows)")

    # Spot check
    print("\nMost recent COBI ratings (top 20):")
    latest = final_df[final_df['most_recent'] == 1].head(20)
    print(latest[['rank', 'team', 'rating', 'games_played',
                  'last_match_date', 'last_match']].to_string(index=False))


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    scrape = '--no-scrape' not in sys.argv
    run_pipeline(scrape=scrape)
