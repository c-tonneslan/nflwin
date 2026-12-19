# nflwin

[![CI](https://github.com/c-tonneslan/nflwin/actions/workflows/ci.yml/badge.svg)](https://github.com/c-tonneslan/nflwin/actions/workflows/ci.yml)

An NFL in-game win probability model built from 225,530 plays across the 2018-2023 seasons: trained on 2018-2021 (148,232 plays), with 2022 (38,365 plays) held out as the XGBoost early-stopping validation set, and tested on all of 2023. Two models for comparison: a plain logistic regression and a gradient-boosted tree ensemble (XGBoost). Charts and findings are below.

The data is nflfastR's public play-by-play, pulled from the [nflverse-data](https://github.com/nflverse/nflverse-data) releases. Nothing fancy on the data side, just the standard game-state features you'd find on a betting board.

## Headline numbers (held-out 2023 season, 38,933 plays)

| model              | log loss | brier  | auc    |
|--------------------|----------|--------|--------|
| constant 0.5       | 0.6931   | 0.2500 | 0.500  |
| score-only logit   | 0.5039   | 0.1692 | 0.833  |
| logistic (9 feats) | **0.4891** | **0.1634** | 0.840  |
| xgboost            | 0.4913   | 0.1636 | **0.842** |

A few quick takeaways:

- The score-only baseline already gets you to AUC 0.83. It isn't fitted: it's a fixed logistic curve on score margin, `1 / (1 + exp(-0.16 * margin))`, with the 0.16 slope hard-coded in `train.py`. That's the bar.
- Adding clock, down, distance, field position, and timeouts buys you under a point of AUC (0.833 to 0.840) and about 3% in log loss. Not nothing, but it's small.
- XGBoost does not beat the logistic at the aggregate level. It edges it on AUC (0.842 vs 0.840) but is slightly worse on log loss and Brier. With early stopping on 2022 it stops after about 60 trees, so it's a fairly shallow ensemble.

## What predicts winning?

![feature importance](charts/importance.png)

Score differential is nearly four-fifths of the signal (0.78 of XGBoost's normalized importance). Quarter and time remaining together are about another 10%. Down and distance, field position, and timeouts split the rest. That matches intuition: the model is mostly answering "how big is the lead and how much time is left to blow it?"

## Calibration

![calibration](charts/calibration.png)

All three models sit pretty close to the diagonal. The score-only curve runs above it through the middle and upper range (it's too cautious about the leading team). The 9-feature logistic is the tightest fit; XGBoost is a little underconfident at both ends, giving trailing teams too much chance below about 0.35 and leaders too little above about 0.6.

## WP vs score margin, broken out by quarter

![margin grid](charts/margin_grid.png)

This is the chart that makes the model click. In Q1, a 7-point lead is worth about 70%. By Q4 the same lead is worth 85%+. The curve gets steeper as the game wears on because there's less time to recover.

## Game replay: Super Bowl LVIII

![Super Bowl LVIII](charts/sb_lviii.png)

SF @ KC, the model rolling through the full game. The blue troughs in Q2 and Q3 are SF building their lead. The red spike near the end is KC's game-tying drive, then SF retakes a slim lead before overtime. The dashed line is 50/50.

## How it works

Each play in the dataset becomes a training example. Features are the offensive team's game state right before the snap:

- `down`, `ydstogo`, `yardline_100` (yards from offense to opposing endzone)
- `score_differential`, `qtr`, `game_seconds_remaining`, `half_seconds_remaining`
- `posteam_timeouts_remaining`, `defteam_timeouts_remaining`

Label is whether the offensive team eventually won the game (0/1, ties dropped). Both models are fit on 2018-2021. 2022 is used only as the validation set for XGBoost early stopping, and 2023 is the untouched test set. No play from a test game ever leaks into training or early stopping.

The logistic model standardizes the features first, then fits with L2 regularization (C=1.0). The XGBoost model is capped at 1,000 trees (max depth 5, learning rate 0.05, 0.85 row/column subsampling, `hist` for speed) with early stopping after 25 rounds without improvement in 2022 log loss; on the current data it stops at iteration 61.

## Reproducing

```
pip install -r requirements.txt
make all        # fetch + dataset + train + charts
make test       # runs the smoke tests
```

`make fetch` pulls about 580 MB of CSVs. The full pipeline finishes in a few minutes on a laptop.

## Predicting a single state

```
$ python scripts/predict.py --down 3 --ydstogo 8 --yardline 65 \
    --margin -7 --seconds-left 480 --qtr 4 --to-off 2 --to-def 3
wp = 0.225  (xgb)
```

That's a typical "down 7 with 8 minutes left, 3rd and 8 from your own 35" situation. Model says a bit under 1 in 4.

## Repo layout

```
scripts/fetch.py          download nflfastR CSVs
scripts/build_dataset.py  duckdb-driven feature table -> parquet
scripts/train.py          train logit + xgboost, save metrics + calibration
scripts/charts.py         render the four charts
scripts/predict.py        score a single game state from the CLI
tests/test_smoke.py       sanity checks on the trained model
```

## Caveats

The features are intentionally minimal. A serious version would also include team strength priors (vegas spread, EPA-per-play), weather, and home/away. Adding any of those would close the gap to the published nflfastR WP model, which lives around AUC 0.86 on the same kind of holdout.

## License

MIT
