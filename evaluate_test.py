"""One-time evaluation of FROZEN models on the reserved 2025 season. No training, tuning, or model selection.
Usage: python evaluate_test.py [--frozen runs/final_dev] [--year 2025]
Team-strength priors for 2025 games use only earlier 2025 games, exactly as for training/development seasons."""
from __future__ import annotations
import argparse
import hashlib
import json
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from data_pipeline import GRID, add_priors, build_game, canonical_schedule, get_file, write_json
from evaluate import metrics, paired_bootstrap, per_game, plots

HERE = Path(__file__).resolve().parent


class Network(nn.Module):
    """Identical to the network defined in train.neural (same layer names and shapes)."""
    def __init__(self, n_state, n_event, with_events):
        super().__init__(); self.with_events = with_events
        self.state = nn.Sequential(nn.Linear(n_state, 32), nn.ReLU())
        if with_events:
            self.conv = nn.Sequential(nn.Conv1d(n_event, 32, 3, padding=1), nn.ReLU(),
                                      nn.Conv1d(32, 64, 3, padding=1), nn.ReLU())
        self.shared = nn.Sequential(nn.Linear(96 if with_events else 32, 64), nn.ReLU(), nn.Dropout(.1))
        self.win = nn.Linear(64, 1); self.score = nn.Linear(64, 1); self.next = nn.Linear(64, 1)

    def forward(self, state, events):
        rep = self.state(state)
        if self.with_events:
            valid = events[:, :, -1].unsqueeze(1)
            enc = self.conv(events.transpose(1, 2)) * valid
            rep = torch.cat([rep, enc.sum(dim=2) / valid.sum(dim=2).clamp_min(1)], dim=1)
        rep = self.shared(rep)
        return self.win(rep).squeeze(1), self.score(rep).squeeze(1), self.next(rep).squeeze(1)


def build_test(year, out):
    schedule, s_entry = get_file(HERE / 'data' / 'raw', year, 'schedule')
    pbp, p_entry = get_file(HERE / 'data' / 'raw', year, 'pbp')
    games, rejected, _ = canonical_schedule(schedule, year)
    games = add_priors(games)
    groups = {str(g): grp for g, grp in pbp.groupby(pbp.game_id.astype(str), sort=False)}
    parts, audit, accepted = [], [{**r, 'season': year, 'stage': 'schedule'} for r in rejected], []
    for _, game in games.sort_values(['game_date', 'game_id']).iterrows():
        gid = str(game.game_id)
        try:
            if gid not in groups: raise ValueError('no play-by-play for scheduled game')
            state, seq, z, mask, detail = build_game(groups[gid], game)
            nh, nm = detail.pop('next_home'), detail.pop('next_mask')
            parts.append(dict(state=state, events=seq, z=z, z_mask=mask, y=np.repeat(game.winner, len(GRID)),
                              game_id=np.repeat(gid, len(GRID)), elapsed=GRID.copy(), next_home=nh, next_mask=nm))
            accepted.append({**game.to_dict(), **detail})
        except (ValueError, TypeError, IndexError, KeyError) as exc:
            audit.append({'game_id': gid, 'season': year, 'stage': 'timeline', 'reason': str(exc)})
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    pd.DataFrame(audit, columns=['game_id', 'season', 'stage', 'reason']).to_csv(out / 'excluded_games.csv', index=False)
    pd.DataFrame(accepted).to_csv(out / 'accepted_games.csv', index=False)
    summary = {'year': year, 'scheduled_regular_season_games': int(len(games)), 'accepted_games': len(parts),
               'excluded_games': len(audit), 'snapshots': int(len(data['y'])),
               'home_win_rate': float(np.mean([p['y'][0] for p in parts])),
               'next_score_home_rate': float(data['next_home'][data['next_mask'] > 0].mean()),
               'files': [s_entry, p_entry]}
    return data, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frozen', default='runs/final_dev'); ap.add_argument('--year', type=int, default=2025)
    args = ap.parse_args()
    frozen = HERE / args.frozen; out = HERE / 'runs' / f'test_{args.year}'
    if out.exists() and (out / 'metrics.json').exists():
        raise SystemExit(f'{out} already has results. The test season is evaluated once; refusing to overwrite.')
    out.mkdir(parents=True, exist_ok=True)
    # Verify the frozen artifacts are byte-identical to what was frozen before looking at test data.
    for line in (frozen / 'FROZEN_SHA256.txt').read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256((HERE / path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Frozen file changed: {path}')
    dev = json.loads((frozen / 'metrics.json').read_text())
    data, summary = build_test(args.year, out)
    print(json.dumps({k: v for k, v in summary.items() if k != 'files'}, indent=1), flush=True)
    train_rate = json.loads((HERE / 'processed' / 'data_summary.json').read_text())['train']['home_win_rate']
    preds = {'constant': np.full(len(data['y']), train_rate)}
    for name in ['logistic', 'boosted_tree']:
        with (frozen / f'{name}.pkl').open('rb') as f: preds[name] = pickle.load(f).predict_proba(data['state'])[:, 1]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st = torch.as_tensor(data['state'], dtype=torch.float32, device=device)
    ev = torch.as_tensor(data['events'], dtype=torch.float32, device=device)
    aux_rows = []
    for ckpt_path in sorted(frozen.glob('*_seed*.pt')):
        ck = torch.load(ckpt_path, map_location='cpu')
        net = Network(data['state'].shape[1], data['events'].shape[2], ck['with_events'])
        net.load_state_dict(ck['state_dict']); net.to(device).eval()
        with torch.no_grad():
            a, b, c = net(st, ev)
        key = ckpt_path.stem.replace('_seed', '_s')
        preds[key] = torch.sigmoid(a).cpu().numpy()
        task = ck.get('aux_task')
        if task == 'margin':
            v = data['z_mask'].astype(bool); zp = b.cpu().numpy() * ck['z_train_std'] + ck['z_train_mean']
            aux_rows.append({'model': key, 'aux_margin_mae_points': float(np.mean(np.abs(zp[v] - data['z'][v]))),
                             'aux_margin_zero_change_mae_points': float(np.mean(np.abs(data['z'][v])))})
        elif task == 'next':
            v = data['next_mask'].astype(bool); t = data['next_home'][v]
            p = np.clip(torch.sigmoid(c).cpu().numpy()[v], 1e-6, 1 - 1e-6); r = ck['next_train_rate']
            ll = lambda q: float(-np.mean(t * np.log(q) + (1 - t) * np.log(1 - q)))
            aux_rows.append({'model': key, 'aux_next_log_loss': ll(p), 'aux_next_base_rate_log_loss': ll(np.full_like(p, r)),
                             'aux_next_accuracy': float(np.mean((p > .5) == (t > .5))),
                             'aux_next_base_rate_accuracy': float(np.mean((r > .5) == (t > .5)))})
    records = [{'model': k, **metrics(data['y'], p, data['game_id'], data['elapsed'])} for k, p in preds.items()]
    seeds = sorted({int(k.rsplit('_s', 1)[1]) for k in preds if '_s' in k and k.rsplit('_s', 1)[1].isdigit()})
    # Pre-specified comparisons (same as development): aux vs win-only, aux vs shuffled, CNN vs MLP, MLP vs logistic.
    pairs = [('cnn_aux_margin_1', 'cnn_win_only'), ('cnn_aux_next_1', 'cnn_win_only'),
             ('cnn_aux_margin_shuffled_1', 'cnn_win_only'), ('cnn_aux_next_shuffled_1', 'cnn_win_only'),
             ('cnn_aux_margin_1', 'cnn_aux_margin_shuffled_1'), ('cnn_aux_next_1', 'cnn_aux_next_shuffled_1'),
             ('cnn_win_only', 'state_mlp'), ('state_mlp', 'logistic'), ('cnn_aux_margin_1', 'logistic'),
             ('cnn_aux_next_1', 'logistic')]
    frame = pd.DataFrame({'game_id': data['game_id'], 'elapsed': data['elapsed'], 'y': data['y']})

    def per_game_metric(p, metric):
        f = frame.copy(); q = np.clip(p, 1e-6, 1 - 1e-6)
        if metric == 'log_loss': f['v'] = -(f.y * np.log(q) + (1 - f.y) * np.log(1 - q))
        else: f['v'] = (q - f.y) ** 2
        if metric == 'first_half_brier': f = f[f.elapsed <= 1200]
        return f.groupby('game_id').v.mean()

    def pick(name, s): return preds[name] if name in preds else preds[f'{name}_s{s}']
    comparisons = {}
    for new, old in pairs:
        for metric in ['first_half_brier', 'regulation_brier', 'log_loss']:
            d = np.mean([(per_game_metric(pick(new, s), metric) - per_game_metric(pick(old, s), metric)).to_numpy()
                         for s in seeds], axis=0)
            draws = np.random.default_rng(500).choice(d, size=(1000, len(d)), replace=True).mean(axis=1)
            comparisons[f'{new}__vs__{old}__{metric}'] = {'difference_new_minus_old': float(d.mean()),
                'low95': float(np.quantile(draws, .025)), 'high95': float(np.quantile(draws, .975))}
    write_json(out / 'metrics.json', {'data': summary, 'records': records, 'aux': aux_rows, 'comparisons': comparisons,
               'frozen_from': str(frozen), 'dev_training_config': dev.get('training'), 'seeds': seeds,
               'note': 'Single evaluation of frozen models; paired whole-game bootstrap, 1,000 resamples.'})
    pd.DataFrame({**{k: data[k] for k in ['game_id', 'elapsed', 'y', 'z', 'z_mask']}, **preds}).to_csv(
        out / 'test_predictions.csv.gz', index=False)
    s0 = seeds[0]
    plots(data, {k: v for k, v in preds.items() if k in ['logistic', 'boosted_tree', f'cnn_win_only_s{s0}',
              f'cnn_aux_margin_1_s{s0}', f'cnn_aux_next_1_s{s0}']}, out / 'figures', label=f'{args.year} test')
    print('done', flush=True)


if __name__ == '__main__':
    main()
