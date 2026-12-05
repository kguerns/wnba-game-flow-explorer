"""Leakage and sanity tests for v2 Elo features (synthetic games, not basketball results)."""
import unittest
import datetime as dt
import pandas as pd
from features_v2 import elo_table, MEAN


def games(result_flip=False):
    d = lambda k: dt.date(2020, 6, k)
    rows = [('g1', d(1), 'A', 'B', 90, 80), ('g2', d(1), 'C', 'D', 70, 75),
            ('g3', d(2), 'A', 'C', 88, 86), ('g4', d(3), 'B', 'D', 60, 70)]
    if result_flip: rows[0] = ('g1', d(1), 'A', 'B', 70, 95)
    df = pd.DataFrame(rows, columns=['game_id', 'game_date', 'home_id', 'away_id', 'final_home', 'final_away'])
    df['season'] = 2020
    return df


class EloTests(unittest.TestCase):
    def test_first_games_start_at_mean(self):
        e = elo_table(games())
        self.assertEqual(e.loc['g1'].home_elo, MEAN); self.assertEqual(e.loc['g2'].away_elo, MEAN)

    def test_result_affects_only_later_dates(self):
        a, b = elo_table(games()), elo_table(games(result_flip=True))
        for gid in ['g1', 'g2']:  # the game itself and a same-day game
            self.assertEqual(tuple(a.loc[gid]), tuple(b.loc[gid]))
        self.assertNotEqual(a.loc['g3'].home_elo, b.loc['g3'].home_elo)  # team A later

    def test_offseason_regression(self):
        df = games(); later = df.iloc[[0]].copy()
        later['game_id'] = 'g5'; later['game_date'] = dt.date(2021, 6, 1); later['season'] = 2021
        e = elo_table(pd.concat([df, later], ignore_index=True))
        end_2020 = elo_table(pd.concat([df, later.assign(season=2020, game_date=dt.date(2020, 7, 1))],
                                       ignore_index=True)).loc['g5'].home_elo
        self.assertAlmostEqual(e.loc['g5'].home_elo - MEAN, 0.75 * (end_2020 - MEAN))


if __name__ == '__main__':
    unittest.main()
