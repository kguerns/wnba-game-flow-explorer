"""v2 experiment: same models, splits, seeds and settings as v1; only the state inputs gain Elo + lead/sqrt(time).
Reads v1 processed arrays (processed/), writes processed_v2/ and runs/v2_dev/. Never touches 2025 data.
Usage: python v2_elo/run_v2.py [--seeds 42 43 44] [--epochs 12] [--device cuda]"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from features_v2 import V2_NAMES, add_features, all_games, elo_table  # noqa: E402
from data_pipeline import write_json  # noqa: E402


def build(processed_v1=ROOT / 'processed', processed_v2=ROOT / 'processed_v2'):
    config = json.loads((processed_v1 / 'config.json').read_text())
    years = list(range(min(config['train_years']), config['validation_year'] + 1))
    elo = elo_table(all_games(years))
    processed_v2.mkdir(exist_ok=True)
    for split in ['train', 'validation']:
        data = dict(np.load(processed_v1 / f'{split}.npz', allow_pickle=False))
        data['state'] = add_features(data, elo)
        np.savez_compressed(processed_v2 / f'{split}.npz', **data)
    shutil.copy(processed_v1 / 'data_summary.json', processed_v2 / 'data_summary.json')
    config['state_features'] = config['state_features'] + V2_NAMES
    config['v2_note'] = 'v1 state features + cross-season Elo and Brownian-motion lead/time features'
    write_json(processed_v2 / 'config.json', config)
    elo.to_csv(processed_v2 / 'elo_pregame.csv')
    return elo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--device', default='cuda')
    args = ap.parse_args()
    from train import baselines, neural
    build()
    out = ROOT / 'runs' / 'v2_dev'
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f'{out} exists; move it aside before rerunning.')
    baselines(ROOT / 'processed_v2', out)
    neural(ROOT / 'processed_v2', out, seeds=tuple(args.seeds), epochs=args.epochs, lambdas=(1.0,),
           device_name=args.device, aux=('margin', 'margin_shuffled', 'next', 'next_shuffled'))
    write_json(out / 'run_status.json', {'status': 'completed', 'arguments': vars(args)})


if __name__ == '__main__':
    main()
