"""Synthetic unit tests for leakage, labels, metadata, and evaluation. Not basketball results."""
import unittest
import numpy as np
import pandas as pd
from data_pipeline import (GRID, STATE_NAMES, EVENT_NAMES, build_game, canonical_schedule,
                           add_priors, clock_seconds)
from evaluate import metrics,paired_bootstrap


def fixture_game(seed=1,year=2023,gid='1022300001'):
    rng=np.random.default_rng(seed);home=0;away=0;rows=[]
    for action,t in enumerate(range(0,2401,30)):
        period=min((max(t-1,0)//600)+1,4)
        remaining=period*600-t
        actor='h' if rng.random()<.5 else 'v'
        points=int(rng.choice([0,0,1,2,2,3])) if t else 0
        if actor=='h':home+=points
        else:away+=points
        if t==2400 and home==away:home+=2;actor='h';points=2
        rows.append({'game_id':gid,'action_number':action,'period':period,
                     'clock':f'PT{remaining//60:02d}M{remaining%60:02d}.00S',
                     'score_home':str(home),'score_away':str(away),
                     'action_type':'Made Shot' if points else 'Turnover','shot_value':points,
                     'location':actor})
    meta={'game_id':gid,'game_date':pd.Timestamp(year=year,month=6,day=1).date(),
          'home_id':'1','away_id':'2','home_name':'HOME','away_name':'AWAY',
          'final_home':home,'final_away':away,'winner':int(home>away),'season':year,
          'prior_home':0.,'prior_away':0.,'home_missing':1.,'away_missing':1.}
    return pd.DataFrame(rows),meta


class PipelineTests(unittest.TestCase):
    def test_next_scorer_label_is_first_score_strictly_after_t(self):
        events,meta=fixture_game();*_,info=build_game(events,meta)
        sh=events.score_home.astype(float).to_numpy();sa=events.score_away.astype(float).to_numpy()
        times=np.arange(0,2401,30)
        for i,t in enumerate(GRID):
            later=[k for k in range(1,len(times)) if times[k]>t and times[k]<=2400 and (sh[k]>sh[k-1] or sa[k]>sa[k-1])]
            if not later: self.assertEqual(info['next_mask'][i],0);continue
            k=later[0];self.assertEqual(info['next_mask'][i],1)
            self.assertEqual(info['next_home'][i],float(sh[k]>sh[k-1]))

    def test_grid_labels_and_final_mask(self):
        events,meta=fixture_game();s,e,z,mask,info=build_game(events,meta)
        self.assertEqual(s.shape,(79,len(STATE_NAMES)));self.assertEqual(e.shape,(79,30,len(EVENT_NAMES)))
        self.assertEqual(int(mask.sum()),76)
        # All synthetic events are exactly on grid. For t=30 and t=150 compare their recorded margins.
        margin=lambda index:float(events.iloc[index].score_home)-float(events.iloc[index].score_away)
        self.assertAlmostEqual(z[0],margin(5)-margin(1))
        self.assertTrue(np.all(e[:,:,-1].sum(axis=1)<=30))

    def test_future_events_cannot_change_past_inputs(self):
        events,meta=fixture_game();before=build_game(events,meta)
        changed=events.copy();future=changed.index>30
        changed.loc[future,'score_home']=(changed.loc[future,'score_home'].astype(int)+7).astype(str)
        meta2={**meta,'final_home':meta['final_home']+7,'winner':int(meta['final_home']+7>meta['final_away'])}
        after=build_game(changed,meta2)
        # Rows through elapsed 900 are unchanged; future labels can change but inputs cannot.
        np.testing.assert_array_equal(before[0][GRID<=900],after[0][GRID<=900])
        np.testing.assert_array_equal(before[1][GRID<=900],after[1][GRID<=900])

    def test_missing_scores_forward_fill_only(self):
        events,meta=fixture_game();events.loc[2,['score_home','score_away']]=''
        state,*_=build_game(events,meta)
        expected=int(events.iloc[1].score_home)-int(events.iloc[1].score_away)
        self.assertAlmostEqual(float(state[1,0]*30),expected,places=5)

    def test_conflicts_and_incomplete_games_rejected(self):
        events,meta=fixture_game();bad=events.copy();bad.loc[1,'action_number']=0
        with self.assertRaisesRegex(ValueError,'conflicting'):build_game(bad,meta)
        with self.assertRaisesRegex(ValueError,'finish'):build_game(events.iloc[:-1],meta)
        with self.assertRaisesRegex(ValueError,'final score'):build_game(events,{**meta,'final_home':999})

    def test_same_clock_group_is_fully_observed(self):
        events,meta=fixture_game();extra=events.iloc[[2]].copy();extra.action_number=2.5
        extra.action_type='Substitution'
        combined=pd.concat([events,extra],ignore_index=True)
        _,sequence,*_=build_game(combined,meta)
        self.assertEqual(sequence[1,:,-1].sum(),4) # start,30,60,extra60

    def test_overtime_winner_and_regulation_mask(self):
        events,meta=fixture_game();last=events.iloc[-1].copy();last.action_number+=1
        last.period=5;last.clock='PT00M00.00S';last.score_home=str(int(last.score_home)+3)
        otmeta={**meta,'final_home':int(last.score_home),'winner':int(int(last.score_home)>meta['final_away'])}
        state,sequence,z,mask,_=build_game(pd.concat([events,pd.DataFrame([last])]),otmeta)
        regular=build_game(events,meta)
        np.testing.assert_array_equal(state,regular[0]);np.testing.assert_array_equal(z,regular[2])

    def test_schedule_filters_players_and_playoffs(self):
        records=[{'game_id':'1022300001','game_date':'2023-06-01','season_id':'22023',
                   'team_id':1,'matchup':'HOM vs. AWY','pts':80,'wl':'W','player_id':None},
                 {'game_id':'1022300001','game_date':'2023-06-01','season_id':'22023',
                   'team_id':2,'matchup':'AWY @ HOM','pts':75,'wl':'L','player_id':None},
                 {'game_id':'1022300001','game_date':'2023-06-01','season_id':'22023',
                   'team_id':1,'matchup':'HOM vs. AWY','pts':20,'wl':'W','player_id':99},
                 {'game_id':'1042300001','game_date':'2023-09-01','season_id':'42023',
                   'team_id':1,'matchup':'HOM vs. AWY','pts':85,'wl':'W','player_id':None}]
        games,rejected,_=canonical_schedule(pd.DataFrame(records),2023)
        self.assertEqual(len(games),1);self.assertEqual(games.iloc[0].final_home,80)
        self.assertFalse(rejected)

    def test_unknown_game_type_rejected(self):
        with self.assertRaisesRegex(ValueError,'regular-season'):
            canonical_schedule(pd.DataFrame([{'game_id':'1022300001','game_date':'2023-06-01'}]),2023)

    def test_priors_exclude_current_and_same_day_games(self):
        _,meta=fixture_game()
        other={**meta,'game_id':'1022300002','final_home':999}
        tomorrow={**meta,'game_id':'1022300003','game_date':pd.Timestamp('2023-06-02').date()}
        games=add_priors(pd.DataFrame([meta,other,tomorrow]))
        self.assertEqual(games.iloc[0].prior_home,0);self.assertEqual(games.iloc[1].prior_home,0)
        self.assertAlmostEqual(games.iloc[2].prior_home,((meta['final_home']-meta['final_away'])+(999-meta['final_away']))/2)

    def test_metric_equal_game_weight_and_paired_bootstrap(self):
        y=np.array([1,1,0]);p=np.array([1.,1.,1.]);ids=np.array(['a','a','b']);t=np.array([30,60,30])
        self.assertAlmostEqual(metrics(y,p,ids,t)['first_half_brier'],.5,places=5)
        interval=paired_bootstrap(y,p,p,ids,t)
        self.assertEqual(interval['low95'],0);self.assertEqual(interval['high95'],0)

    def test_clock_parsing(self):
        self.assertEqual(clock_seconds('PT08M12.00S'),492)
        self.assertEqual(clock_seconds('08:12'),492)
        with self.assertRaises(ValueError):clock_seconds('not-a-clock')


if __name__=='__main__':unittest.main(verbosity=2)
