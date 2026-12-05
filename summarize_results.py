"""Summarize runs/milestone: seed-averaged metrics, paired comparisons, auxiliary-head learnability,
and matched-epoch differences (aux minus win-only at the same epoch). Development data only."""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd

run = Path(sys.argv[1] if len(sys.argv) > 1 else 'runs/milestone')
m = json.loads((run / 'metrics.json').read_text())
rec = pd.DataFrame(m['records'])
cols = ['first_half_brier', 'regulation_brier', 'regulation_log_loss', 'best_epoch']
aux_cols = [c for c in rec.columns if c.startswith('aux_') and c not in ('aux_task', 'aux_shuffled')]
order = list(dict.fromkeys(rec.model))
print('== Development metrics (neural: mean and s.d. over seeds) ==')
for name in order:
    g = rec[rec.model == name]
    parts = []
    for c in cols + aux_cols:
        if c in g and g[c].notna().any():
            v = g[c].dropna()
            parts.append(f'{c}={v.mean():.4f}' + (f'±{v.std(ddof=1):.4f}' if len(v) > 1 else ''))
    print(f'{name:28s}', ' '.join(parts))

print('\n== Paired first-half Brier difference vs cnn_win_only (mean over seed pairs; 95% game bootstrap) ==')
for k, v in m.get('comparisons', {}).items():
    if k.endswith('_mean_across_seed_pairs'):
        print(f"{k.replace('_mean_across_seed_pairs',''):28s} {v['difference_new_minus_old']:+.4f} "
              f"[{v['low95']:+.4f}, {v['high95']:+.4f}]")

h = pd.read_csv(run / 'training_history.csv')
base = h[h.model == 'cnn_win_only'][['seed', 'epoch', 'validation_first_half_brier']]
print('\n== Matched-epoch difference vs win-only (mean over seeds with both epochs) ==')
for name in [n for n in order if n.startswith('cnn_aux')]:
    j = h[h.model == name].merge(base, on=['seed', 'epoch'], suffixes=('', '_win'))
    j['d'] = j.validation_first_half_brier - j.validation_first_half_brier_win
    d = j.groupby('epoch').d.agg(['mean', 'count'])
    print(f'{name:28s}', ' '.join(f'e{e}:{r["mean"]:+.4f}(n{int(r["count"])})' for e, r in d.iterrows()))


# Extra paired comparisons on saved development predictions: per-game metric differences averaged over
# seed pairs, then a whole-game bootstrap (1,000 resamples). Exploratory; conditional on trained models.
pred = pd.read_csv(run / 'validation_predictions.csv.gz', dtype={'game_id': str})
seeds = sorted(rec.seed.dropna().astype(int).unique())


def per_game_metric(p, metric):
    f = pred[['game_id', 'elapsed', 'y']].copy()
    q = np.clip(p, 1e-6, 1 - 1e-6)
    if metric == 'first_half_brier':
        f['v'] = (q - f.y) ** 2; f = f[f.elapsed <= 1200]
    elif metric == 'regulation_brier':
        f['v'] = (q - f.y) ** 2
    else:
        f['v'] = -(f.y * np.log(q) + (1 - f.y) * np.log(1 - q))
    return f.groupby('game_id').v.mean()


def compare(new, old, metric):
    def col(name, s): return pred[name] if name in pred else pred[f'{name}_s{s}']
    d = np.mean([(per_game_metric(col(new, s), metric) - per_game_metric(col(old, s), metric)).to_numpy()
                 for s in seeds], axis=0)
    draws = np.random.default_rng(500).choice(d, size=(1000, len(d)), replace=True).mean(axis=1)
    return f'{d.mean():+.4f} [{np.quantile(draws, .025):+.4f}, {np.quantile(draws, .975):+.4f}]'


pairs = [('cnn_aux_margin_1', 'cnn_win_only'), ('cnn_aux_next_1', 'cnn_win_only'),
         ('cnn_aux_margin_1', 'cnn_aux_margin_shuffled_1'), ('cnn_aux_next_1', 'cnn_aux_next_shuffled_1'),
         ('cnn_win_only', 'state_mlp'), ('state_mlp', 'logistic'), ('cnn_aux_margin_1', 'logistic')]
print('\n== Paired differences (new minus old; negative favors new) ==')
print(f'{"new vs old":56s} {"first-half Brier":26s} {"regulation Brier":26s} log loss')
for new, old in pairs:
    if (new in pred or f'{new}_s{seeds[0]}' in pred) and (old in pred or f'{old}_s{seeds[0]}' in pred):
        print(f'{new + " vs " + old:56s} ' + ' '.join(f'{compare(new, old, k):26s}' for k in
              ['first_half_brier', 'regulation_brier', 'log_loss']))
