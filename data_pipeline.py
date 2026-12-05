"""Past-only WNBA snapshots. No PyTorch dependency; independently testable."""
from __future__ import annotations
import hashlib
import json
import re
import urllib.error
import urllib.request
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/'
CATEGORIES = ['made2', 'made3', 'missed', 'freethrow', 'rebound', 'turnover',
              'foul', 'timeout', 'substitution', 'other']
STATE_NAMES = ['margin_div30', 'remaining_div2400', 'margin_time_interaction',
               'prior_home_margin_div20', 'prior_away_margin_div20',
               'prior_difference_div20', 'home_history_missing', 'away_history_missing',
               'quarter1', 'quarter2', 'quarter3', 'quarter4']
EVENT_NAMES = CATEGORIES + ['home_actor', 'away_actor', 'neutral_actor',
                           'age_div600', 'gap_div120', 'home_score_change_div3',
                           'away_score_change_div3', 'valid']
GRID = np.arange(30, 2400, 30)


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False))


def normalize_columns(frame):
    frame = frame.copy()
    names = []
    for c in frame.columns:
        c = re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', str(c))
        names.append(re.sub(r'[^a-z0-9]+', '_', c.lower()).strip('_'))
    if len(names) != len(set(names)):
        raise ValueError('Column normalization produced duplicate names; inspect schema.')
    frame.columns = names
    aliases = {'gameid': 'game_id', 'game_date_est': 'game_date',
               'home_score': 'score_home', 'away_score': 'score_away',
               'visitor_score': 'score_away', 'event_num': 'action_number',
               'event_number': 'action_number', 'quarter': 'period'}
    for old, new in aliases.items():
        if old in frame and new not in frame:
            frame = frame.rename(columns={old: new})
    if 'game_id' in frame:
        frame['game_id'] = (frame.game_id.astype(str).str.replace(r'\.0$', '', regex=True)
                            .str.strip().str.zfill(10))
    return frame


def required(frame, fields, description):
    missing = set(fields) - set(frame.columns)
    if missing:
        raise ValueError(f'{description}: missing {sorted(missing)}. Available: {frame.columns.tolist()}')


def get_file(raw_dir, season, kind):
    raw_dir = Path(raw_dir); raw_dir.mkdir(parents=True, exist_ok=True)
    stems = ([f'wnba_play_by_play_{season}', f'play_by_play_{season}'] if kind == 'pbp'
             else [f'wnba_stats_schedule_{season}', f'wnba_schedule_{season}'])
    tag = 'wnba_stats_pbp' if kind == 'pbp' else 'wnba_stats_schedules'
    candidates = [stem + ext for ext in ['.parquet', '.csv.gz', '.csv'] for stem in stems]
    manifest = []
    for filename in candidates:
        path = raw_dir / filename
        if path.exists() and path.stat().st_size:
            return read_table(path), {'file': str(path), 'url': BASE+tag+'/'+filename,
                                     'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                                     'bytes': path.stat().st_size, 'cached': True}
    for filename in candidates:
        url = BASE + tag + '/' + filename; path = raw_dir / filename
        try:
            print(f'Downloading {filename}', flush=True)
            req = urllib.request.Request(url, headers={'User-Agent': 'CS230-WNBA-course-project/1.0'})
            with urllib.request.urlopen(req, timeout=60) as response:
                data = response.read()
            if len(data) < 100:
                raise ValueError(f'Unexpectedly short download: {url}')
            temp = path.with_name(path.name+'.partial'); temp.write_bytes(data)
            temp.replace(path)
            frame = read_table(path)
            return frame, {'file': str(path), 'url': url,
                           'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data),
                           'downloaded_utc': datetime.now(timezone.utc).isoformat(), 'cached': False}
        except urllib.error.HTTPError as exc:
            manifest.append(f'{filename}: HTTP {exc.code}')
            if exc.code in (401, 403, 429):
                raise RuntimeError(f'Download denied ({exc.code}). Open https://github.com/sportsdataverse/'
                                   f'sportsdataverse-data/releases/tag/{tag} in a browser, download the '
                                   f'{season} seasonal file, and put it in {raw_dir.resolve()}. '
                                   'Re-running will use the local file.') from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f'Cannot reach {url}: {exc}. Download through the release page and '
                               f'put the file in {raw_dir.resolve()}.') from exc
    raise RuntimeError('No supported seasonal file found: ' + '; '.join(manifest))


def read_table(path):
    if str(path).endswith('.parquet'):
        return pd.read_parquet(path)
    return pd.read_csv(path, dtype={'game_id': str, 'GAME_ID': str}, low_memory=False)


def regular_season_only(frame):
    if 'season_type' in frame:
        types = frame.season_type.astype(str).str.lower().str.replace(r'[^a-z0-9]', '', regex=True)
        keep = types.isin(['regularseason', 'regular', '2'])
        if keep.any():
            return frame.loc[keep].copy(), 'season_type'
    if 'season_id' in frame:
        keep = frame.season_id.astype(str).str.match(r'^2\d{4}(?:\.0)?$')
        if keep.any():
            return frame.loc[keep].copy(), 'season_id'
    raise ValueError('No verifiable regular-season metadata. Inspect schedule columns; do not guess game type.')


def canonical_schedule(source, season):
    """Support team-game logs and documented one-game-per-row schedules; reject unknown schemas."""
    frame = normalize_columns(source)
    required(frame, ['game_id', 'game_date'], 'schedule')
    frame, filter_field = regular_season_only(frame)
    if 'player_id' in frame:
        player = pd.to_numeric(frame.player_id, errors='coerce')
        frame = frame[player.isna() | (player == 0)].copy()
    result, rejected = [], []
    if {'team_id', 'matchup', 'pts'}.issubset(frame.columns):
        for gid, group in frame.groupby('game_id', sort=False):
            home = group[group.matchup.astype(str).str.contains(r'\bvs\.?\s', case=False, regex=True)]
            away = group[group.matchup.astype(str).str.contains('@', regex=False)]
            def one_team(rows):
                uniq = rows.drop_duplicates(subset=['team_id', 'pts', 'game_date'])
                return uniq.iloc[0] if len(uniq) == 1 else None
            home, away = one_team(home), one_team(away)
            if home is None or away is None:
                rejected.append({'game_id': gid, 'reason': 'schedule does not identify one home and one away team'})
                continue
            try:
                hs, vs = float(home.pts), float(away.pts)
                if not np.isfinite([hs, vs]).all() or hs == vs or min(hs,vs) < 0:
                    raise ValueError('invalid final score')
                if str(home.team_id) == str(away.team_id):
                    raise ValueError('same home and away team')
                if 'wl' in group and str(home.wl).upper() in ('W','L'):
                    if (str(home.wl).upper() == 'W') != (hs > vs):
                        raise ValueError('winner and scores disagree')
                if str(home.game_date) != str(away.game_date):
                    raise ValueError('home and away dates disagree')
                result.append({'game_id': gid, 'game_date': home.game_date,
                               'home_id': str(home.team_id), 'away_id': str(away.team_id),
                               'home_name': str(home.get('team_abbreviation', home.team_id)),
                               'away_name': str(away.get('team_abbreviation', away.team_id)),
                               'final_home': hs, 'final_away': vs, 'winner': int(hs > vs), 'season': season})
            except (ValueError, TypeError) as exc:
                rejected.append({'game_id': gid, 'reason': str(exc)})
    else:
        options = {
            'home_id':['home_team_id', 'home_id'], 'away_id':['away_team_id', 'visitor_team_id', 'away_id'],
            'final_home':['score_home', 'home_team_score', 'home_points', 'home_pts'],
            'final_away':['score_away', 'away_team_score', 'away_points', 'away_pts'],
        }
        mapping = {key:next((c for c in choices if c in frame), None) for key,choices in options.items()}
        if any(v is None for v in mapping.values()):
            raise ValueError(f'Unsupported schedule schema: {frame.columns.tolist()}. Need team-game '
                             'logs with matchup/pts, or wide home/away IDs and final scores.')
        for gid, group in frame.groupby('game_id', sort=False):
            row = group.iloc[0]
            if len(group.drop_duplicates()) > 1:
                rejected.append({'game_id':gid,'reason':'conflicting wide schedule rows'});continue
            try:
                hs, vs = float(row[mapping['final_home']]), float(row[mapping['final_away']])
                if not np.isfinite([hs,vs]).all() or hs == vs or min(hs,vs)<0: raise ValueError('invalid final score')
                if str(row[mapping['home_id']]) == str(row[mapping['away_id']]): raise ValueError('same home and away team')
                if 'home_wl' in row and str(row.home_wl).upper() in ('W','L'):
                    if (str(row.home_wl).upper() == 'W') != (hs > vs): raise ValueError('winner and scores disagree')
                result.append({'game_id':gid,'game_date':row.game_date,
                               'home_id':str(row[mapping['home_id']]), 'away_id':str(row[mapping['away_id']]),
                               'home_name':str(row.get('home_team_abbreviation', row[mapping['home_id']])),
                               'away_name':str(row.get('away_team_abbreviation', row[mapping['away_id']])),
                               'final_home':hs,'final_away':vs,'winner':int(hs>vs),'season':season})
            except (ValueError,TypeError) as exc:
                rejected.append({'game_id':gid,'reason':str(exc)})
    games = pd.DataFrame(result)
    if games.empty: raise ValueError('No valid completed regular-season games in schedule.')
    games['game_date'] = pd.to_datetime(games.game_date, errors='coerce', utc=True).dt.date
    if games.game_date.isna().any(): raise ValueError('Unparseable game dates; inspect schedule.')
    return games, rejected, filter_field


def add_priors(games):
    """Last ten score margins. All same-day games updated only after that date's features."""
    games = games.copy()
    for c in ['prior_home','prior_away','home_missing','away_missing']: games[c]=0.0
    for _, season_games in games.groupby('season', sort=True):
        history = defaultdict(lambda:deque(maxlen=10))
        for _, daily in season_games.groupby('game_date', sort=True):
            for idx, row in daily.iterrows():
                for side in ['home', 'away']:
                    previous = history[row[f'{side}_id']]
                    games.loc[idx, f'prior_{side}'] = float(np.mean(previous)) if previous else 0.0
                    games.loc[idx, f'{side}_missing'] = float(not previous)
            for _, row in daily.iterrows():
                margin = row.final_home-row.final_away
                history[row.home_id].append(margin);history[row.away_id].append(-margin)
    return games


def clock_seconds(value):
    value = str(value).strip()
    match = re.fullmatch(r'PT(?:(\d+)M)?([\d.]+)S', value)
    if match: return 60*float(match.group(1) or 0)+float(match.group(2))
    match = re.fullmatch(r'(\d+):([\d.]+)', value)
    if match: return 60*float(match.group(1))+float(match.group(2))
    raise ValueError(f'Unknown clock format: {value!r}')


def category(row):
    text = str(row['action_type']).lower().replace(' ', '').replace('-', '')
    if 'freethrow' in text: return 'freethrow'
    if 'miss' in text: return 'missed'
    if 'made' in text:
        return 'made3' if pd.to_numeric(row.get('shot_value', 2), errors='coerce') == 3 else 'made2'
    for name in ['rebound','turnover','foul','timeout','substitution']:
        if name in text:return name
    return 'other'


def build_game(events, game, length=30):
    """All returned inputs depend only on events at or before each GRID time."""
    events=normalize_columns(events)
    required(events,['action_number','period','clock','score_home','score_away','action_type'], 'play-by-play')
    events=events.copy()
    events['action_number']=pd.to_numeric(events.action_number, errors='raise')
    exact = events.duplicated().sum();events=events.drop_duplicates()
    secondary = 0
    if 'order_index' in events:
        # WNBA Stats attaches secondary records (block, steal) to the primary play's action number.
        # order_index is the source's unique row order; repeated action numbers are allowed only when
        # they share one clock/period and at most one row is a primary (non-empty action_type) play.
        events['order_index']=pd.to_numeric(events.order_index, errors='raise')
        if events.order_index.duplicated().any(): raise ValueError('conflicting repeated order index')
        events=events.sort_values('order_index',kind='stable')
        primary=events.action_type.astype(str).str.strip().replace({'None':'','nan':''}).ne('')
        for _, grp in events[events.action_number.duplicated(keep=False)].groupby('action_number'):
            if grp[['period','clock']].drop_duplicates().shape[0]>1 or primary.loc[grp.index].sum()>1:
                raise ValueError('conflicting repeated action numbers')
            secondary += len(grp)-1
    else:
        events=events.sort_values('action_number',kind='stable')
        if events.action_number.duplicated().any(): raise ValueError('conflicting repeated action numbers')
    events['period']=pd.to_numeric(events.period, errors='raise')
    events['clock_sec']=events.clock.map(clock_seconds)
    if (events.period < 1).any() or not np.equal(events.period, np.floor(events.period)).all():
        raise ValueError('invalid period')
    allowed=np.where(events.period<=4,600,300)
    if ((events.clock_sec<0)|(events.clock_sec>allowed)).any(): raise ValueError('clock out of bounds')
    events['elapsed']=np.where(events.period<=4,(events.period-1)*600,
                               2400+(events.period-5)*300)+allowed-events.clock_sec
    if (np.diff(events.elapsed.to_numpy()) < -1e-6).any(): raise ValueError('clock goes backwards in event order')
    # Trust score fields only on scoring rows (made shots, made free throws). 2017+ files leave other
    # rows blank, but 2014-2016 files write 0-0 on non-scoring rows, and instant-replay rows carry
    # stale snapshots. Scores are then forward-filled from earlier scoring rows only.
    kind=events.action_type.astype(str).str.lower()
    desc=events.get('description', pd.Series('', index=events.index)).astype(str).str.upper()
    scoring=kind.str.contains('made shot', regex=False) | (kind.str.contains('free throw', regex=False) & ~desc.str.startswith('MISS'))
    replay_rows=int(kind.str.contains('instant replay', regex=False).sum())
    for c in ['score_home','score_away']:
        events[c]=events[c].astype(object).where(scoring, None)
        text=events[c].astype(str).str.strip().replace({'':'nan', 'None':'nan','<NA>':'nan'})
        events[c]=pd.to_numeric(text,errors='coerce').ffill().fillna(0)
        if (events[c]<0).any() or not np.equal(events[c],np.floor(events[c])).all():
            raise ValueError('invalid score')
        if (events[c].diff().fillna(events[c].iloc[0])<0).any():
            raise ValueError('score correction decreases score; exclude pending review')
    if events.period.max()<4 or not {1,2,3,4}.issubset(set(events.period)):
        raise ValueError('missing regulation period')
    if abs(events.elapsed.iloc[0])>30: raise ValueError('missing opening events')
    if events[events.period==4].elapsed.max()<2395: raise ValueError('missing regulation finish')
    last=events.iloc[-1]
    if last.score_home!=game['final_home'] or last.score_away!=game['final_away']:
        raise ValueError('last recorded score disagrees with official final score')
    reg=events[events.period<=4].copy()
    reg['delta_home']=reg.score_home.diff().fillna(reg.score_home)
    reg['delta_away']=reg.score_away.diff().fillna(reg.score_away)
    reg['gap']=reg.elapsed.diff().fillna(reg.elapsed)
    reg['cat']=reg.apply(category,axis=1)
    times=reg.elapsed.to_numpy(float)
    scores=reg[['score_home','score_away']].to_numpy(float)
    def score_at(t):
        pos=np.searchsorted(times,t,side='right')-1
        return scores[pos] if pos>=0 else np.zeros(2)
    state=np.zeros((len(GRID),len(STATE_NAMES)),np.float32)
    seq=np.zeros((len(GRID),length,len(EVENT_NAMES)),np.float32)
    target=np.zeros(len(GRID),np.float32);mask=GRID+120<=2400
    for i,t in enumerate(GRID):
        sh,sa=score_at(t);m=sh-sa;r=(2400-t)/2400
        quarter=min(int(t//600),3)
        ph,pa=float(game['prior_home']),float(game['prior_away'])
        state[i,:8]=[m/30,r,(m/30)*r,ph/20,pa/20,(ph-pa)/20,
                     game['home_missing'],game['away_missing']]
        state[i,8+quarter]=1
        end=np.searchsorted(times,t,side='right')
        recent=reg.iloc[max(0,end-length):end]
        offset=length-len(recent)
        for j,(_,row) in enumerate(recent.iterrows(),offset):
            seq[i,j,CATEGORIES.index(row['cat'])]=1
            actor=str(row.get('location','')).lower()
            seq[i,j,len(CATEGORIES)+({'h':0,'home':0,'v':1,'away':1,'visitor':1}.get(actor,2))]=1
            seq[i,j,-5:]=[min(max(t-row.elapsed,0),600)/600,min(row.gap,120)/120,
                          row.delta_home/3,row.delta_away/3,1]
            assert row.elapsed<=t+1e-6
        if mask[i]:
            fh,fa=score_at(t+120);target[i]=(fh-fa)-m
    # Auxiliary label 2: which team scores next after t (regulation only). Label only, never an input.
    scored=reg[(reg.delta_home>0)|(reg.delta_away>0)]
    s_times=scored.elapsed.to_numpy(float)
    s_home=(scored.delta_home>0).to_numpy()&~(scored.delta_away>0).to_numpy()
    s_clear=((scored.delta_home>0)^(scored.delta_away>0)).to_numpy()
    nxt=np.searchsorted(s_times,GRID,side='right')
    next_mask=np.array([k<len(s_times) and bool(s_clear[k]) for k in nxt],np.float32)
    next_home=np.array([float(s_home[k]) if next_mask[i] else 0. for i,k in enumerate(nxt)],np.float32)
    return state,seq,target,mask,{'next_home':next_home,'next_mask':next_mask,'exact_duplicates_removed':int(exact), 'secondary_records':int(secondary), 'replay_scores_ignored':replay_rows, 'regulation_events':len(reg)}


def prepare(raw_dir, out_dir, train_years, val_year, length=30):
    out=Path(out_dir);out.mkdir(parents=True,exist_ok=True)
    write_json(out/'config.json',{'train_years':train_years,'validation_year':val_year,
               'test_year':2025,'test_accessed':False,'window':length,'grid_seconds':30,
               'state_features':STATE_NAMES,'event_features':EVENT_NAMES})
    if val_year>2024 or not train_years or max(train_years)>=val_year:
        raise ValueError('The milestone keeps 2025 untouched and validation separate.')
    provenance=[];schema={};audit=[];metadata=[];event_files={}
    for year in sorted(set(train_years+[val_year])):
        schedule,entry=get_file(raw_dir,year,'schedule');provenance.append(entry)
        schema[f'schedule_{year}']={'rows':len(schedule),'columns':schedule.columns.tolist()}
        write_json(out/'raw_schemas.json',schema);write_json(out/'download_manifest.json',provenance)
        games,rejected,field=canonical_schedule(schedule,year)
        audit.extend({**r,'season':year,'stage':'schedule'} for r in rejected)
        metadata.append(games)
        pbp,entry=get_file(raw_dir,year,'pbp');provenance.append(entry)
        schema[f'pbp_{year}']={'rows':len(pbp),'columns':pbp.columns.tolist(),'regular_filter':field}
        pbp=normalize_columns(pbp);required(pbp,['game_id'],'play-by-play')
        event_files[year]=pbp
        write_json(out/'raw_schemas.json',schema);write_json(out/'download_manifest.json',provenance)
    games=add_priors(pd.concat(metadata,ignore_index=True))
    if games.game_id.duplicated().any():raise ValueError('A game ID appears in more than one season.')
    blocks={'train':[],'validation':[]};accepted=[]
    for year,pbp in event_files.items():
        groups={gid:group for gid,group in pbp.groupby('game_id',sort=False)}
        for _,game in games[games.season==year].sort_values(['game_date','game_id']).iterrows():
            gid=game.game_id
            try:
                if gid not in groups:raise ValueError('no play-by-play for scheduled game')
                state,seq,z,mask,detail=build_game(groups[gid],game,length)
                next_home,next_mask=detail.pop('next_home'),detail.pop('next_mask')
                split='train' if year in train_years else 'validation'
                blocks[split].append((state,seq,z,mask,np.repeat(game.winner,len(GRID)),
                                      np.repeat(gid,len(GRID)),np.repeat(year,len(GRID)),GRID.copy(),
                                      next_home,next_mask))
                accepted.append({**game.to_dict(),'split':split,**detail})
            except (ValueError,TypeError,IndexError,KeyError) as exc:
                audit.append({'game_id':gid,'season':year,'stage':'timeline','reason':str(exc)})
    names=['state','events','z','z_mask','y','game_id','season','elapsed','next_home','next_mask']
    counts={}
    for split,parts in blocks.items():
        if len(parts)<10:
            write_json(out/'exclusions.json',audit)
            raise ValueError(f'Only {len(parts)} valid {split} games. Inspect exclusions.json; do not train blindly.')
        arrays={name:np.concatenate([part[i] for part in parts]) for i,name in enumerate(names)}
        if len(np.unique(arrays['y']))!=2:raise ValueError('Only one winner class found.')
        np.savez_compressed(out/f'{split}.npz',**arrays)
        counts[split]={'games':len(parts),'snapshots':len(arrays['y']),
                       'first_half_snapshots':int((arrays['elapsed']<=1200).sum()),
                       'scoring_targets':int(arrays['z_mask'].sum()),
                       'next_score_targets':int(arrays['next_mask'].sum()),
                       'next_score_home_rate':float(arrays['next_home'][arrays['next_mask']>0].mean()),
                       'home_win_rate':float(np.mean([p[4][0] for p in parts]))}
    if set(np.concatenate([p[5] for p in blocks['train']])) & set(np.concatenate([p[5] for p in blocks['validation']])):
        raise AssertionError('Split game overlap')
    pd.DataFrame(accepted).to_csv(out/'accepted_games.csv',index=False)
    examples=[]
    for split,parts in blocks.items():
        for part in parts[:2]:
            state,seq,z,zmask,y,gids,years,elapsed,_,_=part
            for index in [0,19,39,59,75,78]:
                examples.append({'split':split,'game_id':str(gids[index]),'elapsed_seconds':int(elapsed[index]),
                    'home_minus_away_score':float(state[index,0]*30),
                    'events_observed_in_window':int(seq[index,:,-1].sum()),
                    'winner_label':int(y[index]),'future_margin_change_label':float(z[index]) if zmask[index] else None,
                    'scoring_label_available':bool(zmask[index])})
    pd.DataFrame(examples).to_csv(out/'snapshot_examples.csv',index=False)
    pd.DataFrame(audit,columns=['game_id','season','stage','reason']).to_csv(out/'excluded_games.csv',index=False)
    counts['excluded_games']=len(audit);counts['data_kind']='real_wnba';counts['test_accessed']=False
    counts['by_season']=pd.DataFrame(accepted).groupby(['season','split']).size().reset_index(name='accepted_games').to_dict('records')
    write_json(out/'data_summary.json',counts)
    print(json.dumps(counts,indent=2),flush=True)
    return counts
