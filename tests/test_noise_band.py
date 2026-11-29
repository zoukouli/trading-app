"""Tests for the QQQ opening-range + noise-band strategy."""

import copy

import numpy as np
import pandas as pd
import pytest

from reversal_lab.noise_band import DEFAULTS, build_features, run, signal_matrix, simulate, to_day_matrix
from reversal_lab.noise_band.data import parse_databento_csv, synthetic_qqq
from reversal_lab.noise_band.strategy import MINUTES, check_minutes, first_signals


@pytest.fixture(scope="module")
def dm():
    return to_day_matrix(synthetic_qqq(years=0.5, seed=3))


def P(**kw):
    p = copy.deepcopy(DEFAULTS)
    p.update(kw)
    return p


def test_matrix_shape_and_rth_only(dm):
    assert dm.close.shape[1] == MINUTES
    assert np.isfinite(dm.close).all()  # synthetic data has every bar


def test_noise_band_uses_only_previous_days(dm):
    f = build_features(dm, DEFAULTS)
    d, lb = 30, DEFAULTS["noise_lookback_days"]
    move = np.abs(dm.close / f.day_open[:, None] - 1)
    expected = move[d - lb:d].mean(axis=0) * DEFAULTS["noise_mult"]
    np.testing.assert_allclose(f.sigma[d], expected)
    assert np.isnan(f.sigma[lb - 1]).all() and np.isfinite(f.sigma[lb]).all()


def test_atr_uses_previous_days(dm):
    f = build_features(dm, DEFAULTS)
    hi, lo = dm.high.max(axis=1), dm.low.min(axis=1)
    close = dm.close[:, -1]
    tr = np.maximum(hi[1:] - lo[1:], np.maximum(abs(hi[1:] - close[:-1]), abs(lo[1:] - close[:-1])))
    assert f.atr[10] == pytest.approx(tr[4:9].mean())  # sessions 5..9 (tr index = session - 1)


@pytest.mark.parametrize("gap", [False, True])
def test_signals_do_not_depend_on_the_future(dm, gap):
    """Truncate the data at day d, minute k: every signal up to that point must be unchanged."""
    p = P(gap_adjust=gap)
    full = signal_matrix(dm, build_features(dm, p), p)
    rng = np.random.default_rng(0)
    for d in rng.integers(25, len(dm), 6):
        for k in check_minutes(p)[::7]:
            part_dm = dm.head(d + 1, last_minute=k)
            part = signal_matrix(part_dm, build_features(part_dm, p), p)
            np.testing.assert_array_equal(part[:d], full[:d])
            np.testing.assert_array_equal(part[d, :k + 1], full[d, :k + 1])


def test_future_perturbation_leaves_past_trades_unchanged(dm):
    base = run(dm, DEFAULTS)
    cut = 80
    alt = dm.head(len(dm))
    rng = np.random.default_rng(1)
    for a in (alt.open, alt.high, alt.low, alt.close):
        a[cut:] *= 1 + rng.normal(0, 0.01, a[cut:].shape)
    pert = run(alt, DEFAULTS)
    a = base[base["day"] < cut].reset_index(drop=True)
    b = pert[pert["day"] < cut].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)


def test_one_trade_per_day_and_signal_times(dm):
    t = run(dm, DEFAULTS)
    assert t["date"].is_unique
    assert set(t["signal_time"]) <= {f"{h:02d}:{m:02d}" for h in range(10, 15) for m in range(0, 60, 10)}
    assert (t["signal_time"] <= "14:00").all()
    assert (t["entry_bar"] == t["signal_bar"] + 1).all()


def _flat_day_dm(path_by_minute: dict, n_hist: int = 25, base: float = 100.0):
    """n_hist quiet days (small known moves) then one day whose closes follow ``path_by_minute``."""
    days = n_hist + 1
    close = np.full((days, MINUTES), base)
    rng = np.random.default_rng(0)
    close[:n_hist] += rng.normal(0, 0.05, (n_hist, MINUTES))
    m = np.arange(MINUTES)
    last = np.interp(m, sorted(path_by_minute), [path_by_minute[k] for k in sorted(path_by_minute)])
    close[-1] = last
    open_ = np.concatenate([np.full((days, 1), base), close[:, :-1]], axis=1)
    high = np.maximum(open_, close) + 0.01
    low = np.minimum(open_, close) - 0.01
    from reversal_lab.noise_band.strategy import DayMatrix
    return DayMatrix(pd.bdate_range("2024-01-01", periods=days), open_, high, low, close,
                     np.ones_like(close))


def test_hand_built_breakdown_buys_puts_and_exits_at_1545():
    # quiet until 10:20, then a steady fall: puts should trigger at the first 10-minute check after
    # price is below range low - 0.3 ATR, the lower band and VWAP
    dm_ = _flat_day_dm({0: 100.0, 50: 100.0, 120: 97.0, 389: 96.0})
    t = run(dm_, DEFAULTS)
    assert len(t) == 1
    tr = t.iloc[0]
    assert tr["side"] == "puts"
    f = build_features(dm_, DEFAULTS)
    k = tr["signal_bar"]
    c = dm_.close[-1, k]
    assert c < f.or_low[-1] - 0.3 * f.atr[-1] and c < f.lower[-1, k] and c < f.vwap[-1, k]
    # the previous check bar did not qualify
    prev = k - 10
    assert not (dm_.close[-1, prev] < f.or_low[-1] - 0.3 * f.atr[-1] and dm_.close[-1, prev] < f.lower[-1, prev])
    assert tr["exit_bar"] == 375  # 15:45 open
    assert tr["exit_px"] == pytest.approx(dm_.open[-1, 375])
    assert tr["gross"] == pytest.approx(tr["entry_px"] - tr["exit_px"])


def test_trailing_exit_gives_back_half():
    # fall sharply, then rebound: with a 1-ATR activation the trail should lock in profit
    dm_ = _flat_day_dm({0: 100.0, 50: 100.0, 100: 96.0, 160: 90.0, 220: 96.0, 389: 99.0})
    f = build_features(dm_, DEFAULTS)
    p = P(trail_activate_atr=0.1)
    t = run(dm_, p)
    tr = t.iloc[0]
    assert tr["trailed"] and tr["exit_bar"] < 375
    best = (tr["entry_px"] - dm_.close[-1, tr["entry_bar"]:tr["exit_bar"]]).max()
    trig_gain = tr["entry_px"] - dm_.close[-1, tr["exit_bar"] - 1]
    assert trig_gain <= 0.5 * best + 1e-9
    assert tr["exit_px"] == pytest.approx(dm_.open[-1, tr["exit_bar"]])
    # an activation level the day never reaches: held to 15:45
    never = run(dm_, P(trail_activate_atr=1e6)).iloc[0]
    assert not never["trailed"] and never["exit_bar"] == 375


def test_costs_subtract_round_trip(dm):
    t0 = run(dm, P(costs={"slippage_per_share": 0.0, "commission_per_share": 0.0}))
    t1 = run(dm, DEFAULTS)
    np.testing.assert_allclose(t0["gross"] - t1["net"], 0.02)


def test_options_overlay_direction(dm):
    t = run(dm, DEFAULTS)
    # option P&L has the same sign as a large underlying move
    big = t[t["ret_pct"].abs() > 1.0]
    assert len(big) and (np.sign(big["opt_ret_pct"]) == np.sign(big["ret_pct"])).all()


def test_parse_databento_csv():
    csv = ("ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol\n"
           "2024-01-02T14:30:00.000000000Z,33,2,1,402.1,402.5,401.9,402.3,12000,QQQ\n"
           "2024-01-02T14:31:00.000000000Z,33,2,1,402.3,402.4,402.0,402.2,9000,QQQ\n").encode()
    df = parse_databento_csv(csv)
    assert len(df) == 2 and df.index[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC")
    dm_ = to_day_matrix(df)
    assert dm_.close[0, 0] == 402.3 and dm_.close[0, 1] == 402.2  # 14:30 UTC = 9:30 New York


def test_databento_portal_csv_loads(tmp_path):
    from reversal_lab.data.loaders import load_csv

    raw = ("ts_event,rtype,publisher_id,instrument_id,open,high,low,close,volume,symbol\n"
           "1704205800000000000,33,2,1,402100000000,402500000000,401900000000,402300000000,12000,QQQ\n")
    (tmp_path / "q.csv").write_text(raw)
    df, _ = load_csv(tmp_path / "q.csv")
    assert df.index[0] == pd.Timestamp("2024-01-02 14:30", tz="UTC") and df["close"].iloc[0] == 402.3
