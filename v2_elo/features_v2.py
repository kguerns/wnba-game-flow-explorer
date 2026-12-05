"""v2 features: cross-season Elo team strength + Brownian-motion (Stern 1994) lead/time features.

Adds columns to the v1 state vector; v1 files are read, never modified.
Elo settings follow FiveThirtyEight's published NBA Elo method and were fixed in advance (not tuned):
K=20, home advantage 100 Elo points, margin-of-victory multiplier, 75% carry-over between seasons,
28 Elo points ~= 1 point of expected margin. Ratings use regular-season results only, processed by date;
every game's pregame rating uses only results from strictly earlier dates (same-day games do not see each other).
"""
from __future__ import annotations
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline import canonical_schedule, get_file  # noqa: E402

K, HOME, CARRY, MEAN, ELO_PER_POINT = 20.0, 100.0, 0.75, 1500.0, 28.0
V2_NAMES = ['elo_diff_div400', 'elo_expected_margin_div10', 'lead_over_sqrt_minutes_div5',
            'expected_margin_sqrt_time_div10', 'stern_z_div5']


def all_games(years):
    frames = []
    for y in years:
        schedule, _ = get_file(ROOT / 'data' / 'raw', y, 'schedule')
        games, _, _ = canonical_schedule(schedule, y)
        frames.append(games)
    return pd.concat(frames, ignore_index=True)


def elo_table(games):
    """Return pregame home/away Elo per game_id (strictly-earlier-date information only)."""
    games = games.sort_values(['game_date', 'game_id']).reset_index(drop=True)
    rating = defaultdict(lambda: MEAN); season_seen = {}
    rows = []
    for (season, date), day in games.groupby(['season', 'game_date'], sort=True):
        for team in set(day.home_id) | set(day.away_id):
            if team in season_seen and season_seen[team] != season:  # off-season regression to the mean
                rating[team] = CARRY * rating[team] + (1 - CARRY) * MEAN
            season_seen[team] = season
        pre = {t: rating[t] for t in set(day.home_id) | set(day.away_id)}
        for _, g in day.iterrows():
            rows.append({'game_id': str(g.game_id), 'home_elo': pre[g.home_id], 'away_elo': pre[g.away_id]})
        for _, g in day.iterrows():  # update only after the whole date is recorded
            diff = pre[g.home_id] + HOME - pre[g.away_id]
            expected = 1 / (1 + 10 ** (-diff / 400))
            mov = abs(g.final_home - g.final_away)
            winner_diff = diff if g.final_home > g.final_away else -diff
            mult = (mov + 3) ** 0.8 / (7.5 + 0.006 * winner_diff)
            change = K * mult * ((1.0 if g.final_home > g.final_away else 0.0) - expected)
            rating[g.home_id] += change; rating[g.away_id] -= change
    return pd.DataFrame(rows).set_index('game_id')


def add_features(data, elo):
    """data: dict of arrays with 'state' (v1 layout) and 'game_id'. Returns a new state matrix."""
    state = data['state']
    margin = state[:, 0] * 30.0
    r = np.clip(state[:, 1], 30 / 2400, 1.0)                    # remaining fraction of regulation
    e = elo.loc[pd.Index(data['game_id'].astype(str))]
    diff = (e.home_elo.to_numpy() + HOME - e.away_elo.to_numpy())
    mu = diff / ELO_PER_POINT                                     # pregame expected home margin (points)
    minutes = r * 40.0
    extra = np.column_stack([
        diff / 400.0,
        mu / 10.0,
        margin / np.sqrt(minutes) / 5.0,
        mu * np.sqrt(r) / 10.0,
        (margin + mu * r) / np.sqrt(minutes) / 5.0,
    ]).astype(np.float32)
    return np.concatenate([state, extra], axis=1)
