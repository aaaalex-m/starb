import pandas as pd

from statarb.validation import benjamini_hochberg, bonferroni, deflated_sharpe, walk_forward


def test_walk_forward_windows_do_not_overlap_and_use_only_the_past():
    index = pd.bdate_range("2020-01-01", periods=20)
    windows = list(walk_forward(index, formation=6, trading=4))
    assert len(windows) == 3
    form, trade = windows[0]
    assert list(form) == list(index[0:6])
    assert list(trade) == list(index[6:10])
    form2, trade2 = windows[1]
    assert trade2[0] > trade[-1]
    assert form2[-1] < trade2[0]


def test_bonferroni_is_stricter_than_raw_five_percent():
    p = pd.Series([0.001, 0.01, 0.04, 0.20])
    flags = bonferroni(p, alpha=0.05)
    # n=4, threshold 0.0125: only 0.001 and 0.01 pass
    assert list(flags) == [True, True, False, False]


def test_benjamini_hochberg_rejects_more_than_bonferroni_on_a_cluster():
    p = pd.Series([0.001, 0.008, 0.012, 0.04, 0.20, 0.50])
    bh = benjamini_hochberg(p, alpha=0.05)
    bonf = bonferroni(p, alpha=0.05)
    assert bh.sum() >= bonf.sum()
    assert bool(bh.iloc[0])


def test_deflated_sharpe_falls_when_more_trials_are_counted():
    high = deflated_sharpe(1.2, n_obs=1000, n_trials=1)
    low = deflated_sharpe(1.2, n_obs=1000, n_trials=200)
    assert high > low
    assert 0.0 <= low <= 1.0


def test_walk_forward_rejects_bad_lengths():
    index = pd.RangeIndex(10)
    try:
        list(walk_forward(index, formation=1, trading=2))
    except ValueError:
        return
    raise AssertionError("expected ValueError")
