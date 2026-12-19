"""Unit tests for the dataset builder on a tiny inline play-by-play fixture.

These run in CI without downloading any nflfastR data.
"""

import numpy as np
import pandas as pd
import pytest

import build_dataset
from build_dataset import FEATURES

STATE = dict(
    down=1, ydstogo=10, yardline_100=75, score_differential=0,
    game_seconds_remaining=3600, half_seconds_remaining=1800, qtr=1,
    posteam_timeouts_remaining=3, defteam_timeouts_remaining=3,
)


def _play(game_id, posteam, play_type, result, **overrides):
    home, away = "PHI", "DAL"
    row = dict(
        game_id=game_id, season=2022, week=1,
        posteam=posteam, defteam=away if posteam == home else home,
        home_team=home, away_team=away,
        play_type=play_type, result=result, **STATE,
    )
    row.update(overrides)
    return row


@pytest.fixture
def pbp_dir(tmp_path):
    rows = [
        # game 1: home team (PHI) wins by 7
        _play("g1", "PHI", "pass", 7),
        _play("g1", "DAL", "run", 7),
        _play("g1", "DAL", "kickoff", 7),        # not a scrimmage play -> dropped
        _play("g1", "PHI", "run", 7, down=None),  # no down -> dropped
        # game 2: away team (DAL) wins by 3
        _play("g2", "DAL", "punt", -3),
        _play("g2", "PHI", "field_goal", -3),
        # game 3: tie -> dropped entirely
        _play("g3", "PHI", "pass", 0),
    ]
    pd.DataFrame(rows).to_csv(tmp_path / "pbp_2022.csv", index=False)
    return tmp_path


def test_labels_winner_from_offense_pov(pbp_dir):
    out = pbp_dir / "plays.parquet"
    build_dataset.build(str(pbp_dir), str(out))
    df = pd.read_parquet(out)

    assert len(df) == 4
    assert set(df["game_id"]) == {"g1", "g2"}  # tie game removed
    won = df.set_index(["game_id", "posteam"])["posteam_won"].to_dict()
    assert won == {("g1", "PHI"): 1, ("g1", "DAL"): 0, ("g2", "DAL"): 1, ("g2", "PHI"): 0}
    for col in FEATURES:
        assert col in df.columns
        assert not df[col].isna().any()


def test_unions_multiple_season_files(pbp_dir):
    extra = pd.DataFrame([_play("g9", "PHI", "pass", 10, season=2023)])
    extra.to_csv(pbp_dir / "pbp_2023.csv", index=False)
    out = pbp_dir / "plays.parquet"
    build_dataset.build(str(pbp_dir), str(out))
    df = pd.read_parquet(out)
    assert sorted(df["season"].unique().tolist()) == [2022, 2023]


def test_missing_data_dir_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        build_dataset.build(str(tmp_path), str(tmp_path / "plays.parquet"))


def test_score_only_baseline_is_symmetric():
    train = pytest.importorskip("train")
    df = pd.DataFrame({"score_differential": [-14, -7, 0, 7, 14]})
    p = train.baseline_prob(df).to_numpy()
    assert p[2] == pytest.approx(0.5)
    assert np.allclose(p + p[::-1], 1.0)  # leading by d mirrors trailing by d
    assert np.all(np.diff(p) > 0)
