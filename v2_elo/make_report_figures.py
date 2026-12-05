"""Report figures (written to figures/): architecture diagram and a 2025 game-flow explorer figure from frozen v2 test predictions.
Game selection is rule-based (not hand-picked): the largest comeback and the median-error game by first-half Brier."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data_pipeline import clock_seconds, normalize_columns  # noqa: E402

OUT = ROOT / 'figures'; OUT.mkdir(parents=True, exist_ok=True)


def architecture():
    fig, ax = plt.subplots(figsize=(7.2, 2.1)); ax.axis('off'); ax.set_xlim(0, 10); ax.set_ylim(0, 3)
    def box(x, y, w, h, text, color='#e8eef7'):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.04', fc=color, ec='#335', lw=.8))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=7.2)
    def arrow(x1, y1, x2, y2): ax.annotate('', (x2, y2), (x1, y1), arrowprops=dict(arrowstyle='->', lw=.8, color='#335'))
    box(0.1, 1.85, 2.3, 0.9, 'Last 30 event records\nConv1d 32 → Conv1d 64\nmean-pool (valid only)')
    box(0.1, 0.25, 2.3, 0.9, 'State: margin, time, Elo,\nlead/√time, team form\nDense 32')
    box(3.4, 1.05, 2.0, 0.9, 'Shared layer\n64 units, ReLU\ndropout 0.1', '#dfeedd')
    box(6.5, 2.05, 3.3, 0.75, 'Win head → P(home wins)\nBCE (always on)', '#f7e8e8')
    box(6.5, 1.12, 3.3, 0.75, 'Margin head → Δ margin next 2 min\nmasked MSE × λ (or shuffled)')
    box(6.5, 0.19, 3.3, 0.75, 'Next-scorer head → P(home next)\nmasked BCE × λ (or shuffled)')
    arrow(2.45, 2.3, 3.35, 1.65); arrow(2.45, 0.7, 3.35, 1.35)
    for y in [2.42, 1.5, 0.57]: arrow(5.45, 1.5, 6.45, y)
    fig.savefig(OUT / 'architecture_final.pdf', bbox_inches='tight'); plt.close(fig)


def explorer():
    pred = pd.read_csv(ROOT / 'runs' / 'test_2025_v2' / 'test_predictions.csv.gz', dtype={'game_id': str})
    seeds = [42, 43, 44]
    pred['CNN win-only'] = np.mean([pred[f'cnn_win_only_s{s}'] for s in seeds], axis=0)
    pred['CNN + margin task'] = np.mean([pred[f'cnn_aux_margin_1_s{s}'] for s in seeds], axis=0)
    pred['Logistic'] = pred['logistic']
    pbp = normalize_columns(pd.read_parquet(ROOT / 'data' / 'raw' / 'wnba_play_by_play_2025.parquet'))
    pbp['game_id'] = pbp.game_id.astype(str)
    margins = {}
    for gid, g in pbp[pbp.game_id.isin(pred.game_id.unique())].groupby('game_id'):
        g = g.sort_values('order_index'); kind = g.action_type.astype(str).str.lower()
        scoring = kind.str.contains('made shot') | (kind.str.contains('free throw') & ~g.description.astype(str).str.upper().str.startswith('MISS'))
        h = pd.to_numeric(g.score_home.where(scoring), errors='coerce').ffill().fillna(0)
        a = pd.to_numeric(g.score_away.where(scoring), errors='coerce').ffill().fillna(0)
        per = g.period.astype(int); c = g.clock.map(clock_seconds)
        el = np.where(per <= 4, (per - 1) * 600 + 600 - c, 2400 + (per - 5) * 300 + 300 - c)
        margins[gid] = pd.DataFrame({'t': el, 'm': (h - a).to_numpy(), 'scoring': scoring.to_numpy(),
                                     'desc': g.description.astype(str).to_numpy(), 'team': g.team_tricode.astype(str).to_numpy()})
    # Rule 1: largest comeback = eventual winner's largest regulation deficit.
    comeback = {gid: (-(d[d.t <= 2400].m).min() if pred[pred.game_id == gid].y.iloc[0] == 1 else (d[d.t <= 2400].m).max())
                for gid, d in margins.items()}
    g1 = max(comeback, key=comeback.get)
    # Rule 2: median first-half Brier (CNN win-only ensemble) = typical game.
    fh = pred[pred.elapsed <= 1200].assign(b=lambda f: (f['CNN win-only'] - f.y) ** 2).groupby('game_id').b.mean()
    g2 = fh.sort_values().index[len(fh) // 2]
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.2), sharex=True, gridspec_kw={'height_ratios': [1.4, 1]}, layout='constrained')
    for col, (gid, label) in enumerate([(g1, f'Largest comeback ({comeback[g1]:.0f}-point deficit overcome)'),
                                        (g2, 'Median-error game')]):
        p = pred[pred.game_id == gid]; d = margins[gid]; won = int(p.y.iloc[0])
        ax = axes[0, col]
        for name, style in [('Logistic', ':'), ('CNN win-only', '-'), ('CNN + margin task', '--')]:
            ax.plot(p.elapsed / 60, p[name], style, lw=1.3, label=name)
        ax.axhline(.5, color='gray', lw=.6); ax.set(ylim=(0, 1), ylabel='P(home wins)',
               title=f'{label}\nGame {gid}: home team {"won" if won else "lost"}')
        # Label the three largest 30-second swings in the CNN probability with the scoring play just before them.
        swing = p.set_index('elapsed')['CNN win-only'].diff().abs().nlargest(3)
        for t, _ in swing.items():
            prior = d[(d.t <= t) & d.scoring]
            if prior.empty: continue
            text = prior.desc.iloc[-1].split('(')[0].strip()[:28]
            ax.annotate(text, (t / 60, float(p.set_index('elapsed').loc[t, 'CNN win-only'])), fontsize=6,
                        xytext=(4, 8), textcoords='offset points', arrowprops=dict(arrowstyle='-', lw=.4))
        axes[1, col].step(d[d.t <= 2400].t / 60, d[d.t <= 2400].m, where='post', color='black', lw=1)
        axes[1, col].axhline(0, color='gray', lw=.6)
        axes[1, col].set(xlabel='Game minute', ylabel='Home − away score')
    axes[0, 0].legend(fontsize=7, loc='lower left')
    fig.savefig(OUT / 'explorer_2025.pdf'); fig.savefig(OUT / 'explorer_2025.png', dpi=150); plt.close(fig)
    print('explorer games:', g1, comeback[g1], g2)


if __name__ == '__main__':
    architecture(); explorer()
