# WNBA Game-Flow Explorer: Does Learning Short-Term Scoring Improve Win Predictions?

CS230 final project (Kristen Guernsey, `kguerns`). A shared 1D-CNN predicts the home team's win probability from
the game state and the last 30 play-by-play events, optionally with an auxiliary short-term-scoring task.
We compare win-only and auxiliary-task networks from identical initial weights, with shuffled-target controls.

Data: public SportsDataverse WNBA Stats play-by-play and schedule releases (downloaded automatically into
`data/raw/`). Splits: train 2014–2023, development 2024, test 2025 (by season).

## Setup

```bash
python3.12 -m venv .venv312 && source .venv312/bin/activate
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu130   # GPU build; CPU also works
```

Exact versions used for the reported results (Ubuntu Linux, NVIDIA RTX 6000 Ada, driver 595.84, CUDA 13.2):

| Package | Version |
|---|---|
| Python | 3.12.16 |
| torch | 2.14.1+cu130 |
| numpy | 2.5.4 |
| pandas | 3.1.1 |
| pyarrow | 26.0.1 |
| scikit-learn | 1.9.1 |
| scipy | 1.18.1 |
| threadpoolctl | 3.8.0 |
| matplotlib | 3.11.2 |

To install these exact versions instead of the minimums in `requirements.txt`:

```bash
pip install numpy==2.5.4 pandas==3.1.1 pyarrow==26.0.1 scikit-learn==1.9.1 scipy==1.18.1 threadpoolctl==3.8.0 matplotlib==3.11.2
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
```

## Reproducing the results

| Step | Command | Output |
|---|---|---|
| Unit tests (leakage, labels, metrics) | `python run.py --self-check` and `(cd v2_elo && python -m unittest test_v2)` | 12 + 3 tests |
| v1: data, baselines, 6 neural variants × 3 seeds | `python run.py --train-years 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 --seeds 42 43 44 --device cuda` | `processed/`, `runs/milestone/` |
| Summarize a development run | `python summarize_results.py runs/final_dev` | tables printed |
| v1 one-time 2025 test (frozen models) | `python evaluate_test.py` | `runs/test_2025/` |
| v2: add Elo + lead/√time features, retrain | `python v2_elo/run_v2.py` | `processed_v2/`, `runs/v2_dev/` |
| v2 follow-up 2025 test (frozen models) | `python v2_elo/evaluate_test_v2.py` | `runs/test_2025_v2/` |
| Report figures | `python v2_elo/make_report_figures.py` | `figures/` |

Before each test, the trained run was frozen by copying it (`runs/milestone/` → `runs/final_dev/`,
`runs/v2_dev/` → `runs/v2_frozen/`) and recording `sha256sum <folder>/*.pt <folder>/*.pkl > <folder>/FROZEN_SHA256.txt`.
Frozen model folders (`runs/final_dev/`, `runs/v2_frozen/`) contain `FROZEN_SHA256.txt`; the test scripts check
these checksums before loading 2025 data and refuse to overwrite existing test results.

### Step-by-step rerun from scratch

Run every command from the repository root with the environment active (`source .venv312/bin/activate`).
GPU training is not bit-for-bit deterministic, so rerun numbers can differ slightly from the reported ones.

0. **Set the existing results aside** (the test scripts refuse to overwrite them, and `run_v2.py` refuses to
   overwrite `runs/v2_dev/`):
   ```bash
   mkdir -p runs/previous && mv runs/final_dev runs/test_2025 runs/v2_dev runs/v2_frozen runs/test_2025_v2 runs/previous/
   ```
1. **Unit tests:**
   ```bash
   python run.py --self-check && (cd v2_elo && python -m unittest test_v2)
   ```
2. **v1 training** (downloads data on first run; an existing `runs/milestone/` is moved to `runs/archive/` automatically):
   ```bash
   python run.py --train-years 2014 2015 2016 2017 2018 2019 2020 2021 2022 2023 --seeds 42 43 44 --device cuda
   ```
3. **Freeze the v1 models:**
   ```bash
   cp -r runs/milestone runs/final_dev && sha256sum runs/final_dev/*.pt runs/final_dev/*.pkl > runs/final_dev/FROZEN_SHA256.txt
   ```
4. **Summarize v1 development results:**
   ```bash
   python summarize_results.py runs/final_dev
   ```
5. **v1 one-time 2025 test:**
   ```bash
   python evaluate_test.py
   ```
6. **v2 training** (needs `processed/` from step 2):
   ```bash
   python v2_elo/run_v2.py
   ```
7. **Freeze the v2 models:**
   ```bash
   cp -r runs/v2_dev runs/v2_frozen && sha256sum runs/v2_frozen/*.pt runs/v2_frozen/*.pkl > runs/v2_frozen/FROZEN_SHA256.txt
   ```
8. **v2 follow-up 2025 test:**
   ```bash
   python v2_elo/evaluate_test_v2.py
   ```
9. **Figures** (explorer and architecture figures from the v2 test predictions; the calibration figure is
   written by step 8 to `runs/test_2025_v2/figures/`):
   ```bash
   python v2_elo/make_report_figures.py
   ```

## Code layout

- `data_pipeline.py` — download, schedule normalization, data cleaning, 30-second snapshots, labels
  (win, 2-minute margin change, next team to score), leakage-safe team-form features.
- `train.py` — baselines (constant, logistic regression, boosted trees) and paired PyTorch models
  (state-only MLP; CNN win-only; CNN + margin / next-scorer task; shuffled-target controls).
- `evaluate.py` — game-weighted Brier score and log loss, paired whole-game bootstrap, calibration plots.
- `evaluate_test.py` — one-time evaluation of frozen v1 models on 2025.
- `run.py` — runs the v1 pipeline end to end.
- `summarize_results.py` — seed-averaged metrics, paired comparisons, matched-epoch differences.
- `test_pipeline.py` — synthetic unit tests (no future information in inputs, label correctness, metrics).
- `v2_elo/` — v2 feature set (cross-season Elo, Brownian-motion lead/time features), its tests, training,
  follow-up test, and report figures. v2 reads v1 processed data and never modifies v1 files.
- `figures/` — figures used in the reports (architecture diagrams, 2025 game-flow explorer, 2025 calibration).
- `runs/` — all results: development runs, frozen models with checksums, 2025 test results, and figures;
  `runs/archive/` holds earlier runs (including the milestone pilot).
- `processed/`, `processed_v2/` — model-ready arrays for v1 and v2; `data/raw/` — downloaded source files.

The milestone and final report sources are kept outside this repository.

AI assistance: ChatGPT and Claude helped with planning, writing code, debugging the data, and drafting.
