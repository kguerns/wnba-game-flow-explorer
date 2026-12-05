"""Follow-up, one-time 2025 evaluation of FROZEN v2 models (features chosen on 2024 only, after the primary v1 test).
Usage: python v2_elo/evaluate_test_v2.py   (expects runs/v2_frozen/ with FROZEN_SHA256.txt)"""
from __future__ import annotations
import hashlib
import json
import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate_test import Network, build_test  # noqa: E402
from evaluate import metrics, plots  # noqa: E402
from data_pipeline import write_json  # noqa: E402
from features_v2 import add_features, all_games, elo_table  # noqa: E402

YEAR = 2025


def main():
    frozen = ROOT / 'runs' / 'v2_frozen'; out = ROOT / 'runs' / f'test_{YEAR}_v2'
    if (out / 'metrics.json').exists():
        raise SystemExit(f'{out} already has results; the follow-up test is run once.')
    out.mkdir(parents=True, exist_ok=True)
    for line in (frozen / 'FROZEN_SHA256.txt').read_text().splitlines():
        digest, path = line.split()
        if hashlib.sha256((ROOT / path).read_bytes()).hexdigest() != digest:
            raise SystemExit(f'Frozen file changed: {path}')
    data, summary = build_test(YEAR, out)
    elo = elo_table(all_games(list(range(2014, YEAR + 1))))  # 2025 ratings use only earlier dates
    data['state'] = add_features(data, elo)
    train_rate = json.loads((ROOT / 'processed_v2' / 'data_summary.json').read_text())['train']['home_win_rate']
    preds = {'constant': np.full(len(data['y']), train_rate)}
    for name in ['logistic', 'boosted_tree']:
        with (frozen / f'{name}.pkl').open('rb') as f: preds[name] = pickle.load(f).predict_proba(data['state'])[:, 1]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    st = torch.as_tensor(data['state'], dtype=torch.float32, device=device)
    ev = torch.as_tensor(data['events'], dtype=torch.float32, device=device)
    aux_rows = []
    for ckpt in sorted(frozen.glob('*_seed*.pt')):
        ck = torch.load(ckpt, map_location='cpu')
        net = Network(data['state'].shape[1], data['events'].shape[2], ck['with_events'])
        net.load_state_dict(ck['state_dict']); net.to(device).eval()
        with torch.no_grad(): a, b, c = net(st, ev)
        key = ckpt.stem.replace('_seed', '_s'); preds[key] = torch.sigmoid(a).cpu().numpy()
        if ck.get('aux_task') == 'next':
            v = data['next_mask'].astype(bool); t = data['next_home'][v]
            p = np.clip(torch.sigmoid(c).cpu().numpy()[v], 1e-6, 1 - 1e-6)
            aux_rows.append({'model': key, 'aux_next_accuracy': float(np.mean((p > .5) == (t > .5)))})
    seeds = sorted({int(k.rsplit('_s', 1)[1]) for k in preds if k.rsplit('_s', 1)[-1].isdigit()})
    preds['cnn_aux_margin_1_ensemble'] = np.mean([preds[f'cnn_aux_margin_1_s{s}'] for s in seeds], axis=0)
    preds['cnn_win_only_ensemble'] = np.mean([preds[f'cnn_win_only_s{s}'] for s in seeds], axis=0)
    records = [{'model': k, **metrics(data['y'], p, data['game_id'], data['elapsed'])} for k, p in preds.items()]
    frame = pd.DataFrame({'game_id': data['game_id'], 'elapsed': data['elapsed'], 'y': data['y']})

    def pgm(p, metric):
        f = frame.copy(); q = np.clip(p, 1e-6, 1 - 1e-6)
        f['v'] = -(f.y * np.log(q) + (1 - f.y) * np.log(1 - q)) if metric == 'log_loss' else (q - f.y) ** 2
        if metric == 'first_half_brier': f = f[f.elapsed <= 1200]
        return f.groupby('game_id').v.mean()

    def pick(n, s): return preds[n] if n in preds else preds[f'{n}_s{s}']
    pairs = [('cnn_aux_margin_1', 'cnn_win_only'), ('cnn_aux_next_1', 'cnn_win_only'),
             ('cnn_aux_margin_1', 'cnn_aux_margin_shuffled_1'), ('cnn_aux_next_1', 'cnn_aux_next_shuffled_1'),
             ('state_mlp', 'logistic'), ('cnn_aux_margin_1', 'logistic'), ('cnn_aux_margin_1_ensemble', 'logistic')]
    comparisons = {}
    for new, old in pairs:
        for metric in ['first_half_brier', 'regulation_brier', 'log_loss']:
            d = np.mean([(pgm(pick(new, s), metric) - pgm(pick(old, s), metric)).to_numpy() for s in seeds], axis=0)
            draws = np.random.default_rng(500).choice(d, size=(1000, len(d)), replace=True).mean(axis=1)
            comparisons[f'{new}__vs__{old}__{metric}'] = {'difference_new_minus_old': float(d.mean()),
                'low95': float(np.quantile(draws, .025)), 'high95': float(np.quantile(draws, .975))}
    write_json(out / 'metrics.json', {'data': {k: v for k, v in summary.items() if k != 'files'}, 'records': records,
               'aux': aux_rows, 'comparisons': comparisons, 'seeds': seeds,
               'note': 'Follow-up test: v2 features chosen on 2024 after the primary v1 2025 test.'})
    pd.DataFrame({**{k: data[k] for k in ['game_id', 'elapsed', 'y']}, **preds}).to_csv(out / 'test_predictions.csv.gz', index=False)
    s0 = seeds[0]
    plots(data, {k: v for k, v in preds.items() if k in ['logistic', f'cnn_win_only_s{s0}', f'cnn_aux_margin_1_s{s0}']},
          out / 'figures', label=f'{YEAR} test (v2)')
    print('done')


if __name__ == '__main__':
    main()
