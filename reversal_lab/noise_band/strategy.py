"""QQQ opening-range + noise-band intraday momentum strategy (rules from a social-media post).

Rules as posted, with the interpretation used here in brackets:

1. Mark the high and low from 9:30 to 9:45 [1-minute bars 9:30-9:44; known at 9:45].
2. Noise band: how far QQQ moved from the open at each minute, averaged over the
   last 20 days, x 1.25 [sigma(m) = 1.25 x mean over the previous 20 sessions of
   |close(m) / open - 1|; bands = today's open x (1 +/- sigma(m)); today's data is
   never used for today's band].
3. From 10:00 to 2:00, check every 10 minutes [at the closes of the bars ending
   10:00, 10:10, ... 14:00].
4. Puts if price closes below (range low - 0.3 x 5-day ATR), below the lower band
   and below VWAP; calls mirrored [5-day ATR = mean true range of the previous 5
   regular-hours sessions; VWAP from 9:30].
5. One trade a day. Fill at the next 1-minute bar's open.
6. Once it is up 4 ATR, sell if it gives back half [gain measured on the
   underlying at bar closes; once the best gain >= 4 x ATR5, exit at the next open
   when the gain falls to <= 50% of the best]. Otherwise out at 3:45
   [open of the 15:45 bar]. There is no stop-loss in the posted rules.

All data are held as a day x minute matrix (rows = sessions, columns = minutes
after 9:30). A value for minute m of day d may only use columns <= m of day d and
earlier rows, which the tests check by truncation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

MINUTES = 390  # 9:30 -> 16:00

DEFAULTS = {
    "symbol": "QQQ",
    "opening_range_minutes": 15,
    "noise_lookback_days": 20,
    "noise_mult": 1.25,
    "gap_adjust": False,          # True: bands from max/min(open, previous close), as some papers do
    "atr_days": 5,
    "atr_buffer": 0.3,
    "check_start": "10:00",
    "check_end": "14:00",
    "check_every_min": 10,
    "require_vwap": True,
    "require_band": True,
    "require_range": True,
    "trail_activate_atr": 4.0,
    "trail_giveback": 0.5,
    "exit_time": "15:45",
    "costs": {"slippage_per_share": 0.01, "commission_per_share": 0.0},
    "options": {"dte_days": 7, "iv_mult": 1.1, "half_spread": 0.03, "contract_mult": 100},
}


def _minute(hhmm: str) -> int:
    h, m = map(int, hhmm.split(":"))
    return (h * 60 + m) - (9 * 60 + 30)


# --------------------------------------------------------------------------- data shaping
@dataclass
class DayMatrix:
    dates: pd.DatetimeIndex     # session dates (naive, New York)
    open: np.ndarray            # shape (days, 390); NaN where no bar
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    volume: np.ndarray

    def __len__(self) -> int:
        return len(self.dates)

    def head(self, n_days: int, last_minute: int | None = None) -> "DayMatrix":
        """Copy truncated to the first n_days; on the last kept day, minutes after
        ``last_minute`` are blanked (used by the look-ahead tests)."""
        out = DayMatrix(self.dates[:n_days], *(a[:n_days].copy() for a in
                        (self.open, self.high, self.low, self.close, self.volume)))
        if last_minute is not None:
            for a in (out.open, out.high, out.low, out.close, out.volume):
                a[-1, last_minute + 1:] = np.nan
        return out


def to_day_matrix(bars: pd.DataFrame) -> DayMatrix:
    """1-minute bars (tz-aware index, bar open time) -> regular-hours day x minute matrix."""
    ny = bars.index.tz_convert("America/New_York")
    mins = (ny.hour * 60 + ny.minute - (9 * 60 + 30)).to_numpy()
    keep = (mins >= 0) & (mins < MINUTES) & (ny.day_of_week < 5)
    b = bars[keep]
    mins = mins[keep]
    day = ny[keep].normalize().tz_localize(None)
    dates = pd.DatetimeIndex(sorted(set(day)))
    row = pd.Series(np.arange(len(dates)), index=dates)[day].to_numpy()
    mats = []
    for col in ("open", "high", "low", "close", "volume"):
        m = np.full((len(dates), MINUTES), np.nan)
        m[row, mins] = b[col].to_numpy(dtype=float)
        mats.append(m)
    return DayMatrix(dates, *mats)


# --------------------------------------------------------------------------- features
@dataclass
class Features:
    day_open: np.ndarray        # (days,)
    sigma: np.ndarray           # (days, 390) noise band half-width, as a fraction
    upper: np.ndarray           # (days, 390)
    lower: np.ndarray
    or_high: np.ndarray         # (days,)
    or_low: np.ndarray
    atr: np.ndarray             # (days,) ATR of previous sessions
    vwap: np.ndarray            # (days, 390)
    close_ff: np.ndarray        # closes forward-filled within each day
    open_ff: np.ndarray
    last_minute: np.ndarray     # (days,) index of the day's last bar
    rv20: np.ndarray            # (days,) previous-20-day realised vol, annualised (options overlay)


def _ffill_rows(a: np.ndarray) -> np.ndarray:
    return pd.DataFrame(a).T.ffill().T.to_numpy()


def build_features(dm: DayMatrix, p: dict) -> Features:
    o_first = dm.open[:, 0].copy()
    # If the 9:30 bar is missing, use the first available bar's open.
    first_idx = np.argmax(np.isfinite(dm.open), axis=1)
    day_open = np.where(np.isfinite(o_first), o_first, dm.open[np.arange(len(dm)), first_idx])
    close_ff = _ffill_rows(dm.close)
    open_ff = np.where(np.isfinite(dm.open), dm.open, close_ff)

    move = np.abs(dm.close / day_open[:, None] - 1)            # today's own moves
    lb = p["noise_lookback_days"]
    sigma = (pd.DataFrame(move).rolling(lb, min_periods=lb).mean().shift(1)  # previous days only
             .to_numpy() * p["noise_mult"])
    sigma = _ffill_rows(sigma)  # a minute missing on old days inherits the previous minute's width

    day_close = np.array([r[np.isfinite(r)][-1] if np.isfinite(r).any() else np.nan for r in dm.close])
    prev_close = np.concatenate([[np.nan], day_close[:-1]])
    if p["gap_adjust"]:
        up_ref = np.fmax(day_open, prev_close)
        dn_ref = np.fmin(day_open, prev_close)
    else:
        up_ref = dn_ref = day_open
    upper = up_ref[:, None] * (1 + sigma)
    lower = dn_ref[:, None] * (1 - sigma)

    k = p["opening_range_minutes"]
    or_high = np.nanmax(dm.high[:, :k], axis=1)
    or_low = np.nanmin(dm.low[:, :k], axis=1)

    d_high = np.nanmax(dm.high, axis=1)
    d_low = np.nanmin(dm.low, axis=1)
    tr = np.fmax(d_high - d_low, np.fmax(np.abs(d_high - prev_close), np.abs(d_low - prev_close)))
    tr[0] = d_high[0] - d_low[0]
    atr = pd.Series(tr).rolling(p["atr_days"], min_periods=p["atr_days"]).mean().shift(1).to_numpy()

    tp = (dm.high + dm.low + dm.close) / 3
    vol = np.nan_to_num(dm.volume)
    pv = np.nancumsum(np.nan_to_num(tp) * vol, axis=1)
    cv = np.cumsum(vol, axis=1)
    cnt = np.cumsum(np.isfinite(tp), axis=1)
    eq = np.nancumsum(np.nan_to_num(tp), axis=1) / np.maximum(cnt, 1)
    vwap = np.where(cv > 0, pv / np.where(cv > 0, cv, 1), eq)

    rets = np.log(day_close / prev_close)
    rv20 = pd.Series(rets).rolling(20, min_periods=20).std().shift(1).to_numpy() * math.sqrt(252)
    last_minute = MINUTES - 1 - np.argmax(np.isfinite(dm.close[:, ::-1]), axis=1)
    return Features(day_open, sigma, upper, lower, or_high, or_low, atr, vwap, close_ff, open_ff,
                    last_minute, rv20)


# --------------------------------------------------------------------------- signals
def check_minutes(p: dict) -> np.ndarray:
    """Bar indices whose *close* is a decision time (bar 29 closes at 10:00)."""
    times = np.arange(_minute(p["check_start"]), _minute(p["check_end"]) + 1, p["check_every_min"])
    return times - 1


def signal_matrix(dm: DayMatrix, f: Features, p: dict) -> np.ndarray:
    """(days, 390) array of +1 (calls), -1 (puts), 0; non-zero only at decision bars."""
    sig = np.zeros(dm.close.shape, dtype=int)
    c = dm.close
    buf = p["atr_buffer"] * f.atr[:, None]
    long_ok = np.ones_like(c, dtype=bool)
    short_ok = np.ones_like(c, dtype=bool)
    if p["require_range"]:
        long_ok &= c > f.or_high[:, None] + buf
        short_ok &= c < f.or_low[:, None] - buf
    if p["require_band"]:
        long_ok &= c > f.upper
        short_ok &= c < f.lower
    if p["require_vwap"]:
        long_ok &= c > f.vwap
        short_ok &= c < f.vwap
    ready = np.isfinite(f.atr)[:, None] & np.isfinite(f.sigma) & np.isfinite(c)
    cols = check_minutes(p)
    mask = np.zeros(c.shape[1], dtype=bool)
    mask[cols] = True
    sig[:, mask] = np.where(long_ok & ready, 1, np.where(short_ok & ready, -1, 0))[:, mask]
    return sig


def first_signals(sig: np.ndarray) -> list[tuple[int, int, int]]:
    """One trade a day: (day, signal bar, direction) of each day's first signal."""
    out = []
    for d in np.flatnonzero((sig != 0).any(axis=1)):
        k = int(np.argmax(sig[d] != 0))
        out.append((int(d), k, int(sig[d, k])))
    return out


# --------------------------------------------------------------------------- exits (vectorised)
def simulate(f: Features, days: np.ndarray, sig_bar: np.ndarray, direction: np.ndarray,
             p: dict) -> dict[str, np.ndarray]:
    """Entry at the open of bar sig_bar+1; trailing / time exit. Vectorised over trades."""
    exit_bar_t = _minute(p["exit_time"])
    n = len(days)
    entry_bar = sig_bar + 1
    entry_px = f.open_ff[days, entry_bar]
    atr = f.atr[days]
    cols = np.arange(MINUTES)[None, :]
    closes = f.close_ff[days]                                   # (n, 390)
    last = np.minimum(f.last_minute[days], exit_bar_t - 1)      # last bar we may still hold through
    live = (cols >= entry_bar[:, None]) & (cols <= last[:, None])
    gain = (closes - entry_px[:, None]) * direction[:, None]
    gain = np.where(live, gain, -np.inf)
    best = np.maximum.accumulate(gain, axis=1)
    armed = best >= p["trail_activate_atr"] * atr[:, None]
    trig = live & armed & (gain <= p["trail_giveback"] * best)
    has = trig.any(axis=1)
    k = np.where(has, trig.argmax(axis=1), last)
    # trailing exit fills at the next bar's open; time exit at the 15:45 open (or last close)
    nxt = np.minimum(k + 1, MINUTES - 1)
    time_px = np.where(f.last_minute[days] >= exit_bar_t, f.open_ff[days, np.minimum(exit_bar_t, MINUTES - 1)],
                       closes[np.arange(n), last])
    exit_px = np.where(has, f.open_ff[days, nxt], time_px)
    exit_bar = np.where(has, nxt, np.where(f.last_minute[days] >= exit_bar_t, exit_bar_t, last))
    c = p["costs"]
    per_share_cost = 2 * (c["slippage_per_share"] + c["commission_per_share"])
    gross = (exit_px - entry_px) * direction
    net = gross - per_share_cost
    return {"entry_bar": entry_bar, "exit_bar": exit_bar, "entry_px": entry_px, "exit_px": exit_px,
            "gross": gross, "net": net, "ret_pct": 100 * net / entry_px, "atr": atr,
            "R_atr": net / atr, "trailed": has}


# --------------------------------------------------------------------------- options overlay (approximate)
def _norm_cdf(x):
    return 0.5 * (1 + np.vectorize(math.erf)(x / math.sqrt(2)))


def bs_price(S, K, T, vol, call: np.ndarray):
    T = np.maximum(T, 1e-6)
    d1 = (np.log(S / K) + 0.5 * vol**2 * T) / (vol * np.sqrt(T))
    d2 = d1 - vol * np.sqrt(T)
    c = S * _norm_cdf(d1) - K * _norm_cdf(d2)
    p_ = K * _norm_cdf(-d2) - S * _norm_cdf(-d1)
    return np.where(call, c, p_)


def options_overlay(f: Features, days, res: dict, direction, p: dict) -> dict[str, np.ndarray]:
    """Approximate at-the-money option P&L with Black-Scholes (r = 0).

    Implied vol is assumed constant through the day at iv_mult x trailing 20-day
    realised vol. That ignores the volatility smile and intraday IV changes (IV
    usually rises on down days, which flatters puts and hurts calls in reality).
    It is an order-of-magnitude illustration, not a substitute for options data.
    """
    o = p["options"]
    S0, S1 = res["entry_px"], res["exit_px"]
    K = np.round(S0)
    vol = np.nan_to_num(f.rv20[days], nan=0.25) * o["iv_mult"]
    vol = np.maximum(vol, 0.08)
    T0 = o["dte_days"] / 365
    held_years = (res["exit_bar"] - res["entry_bar"]) / MINUTES / 252  # trading-day fraction
    call = direction == 1
    p0 = bs_price(S0, K, T0, vol, call) + o["half_spread"]
    p1 = bs_price(S1, K, T0 - held_years, vol, call) - o["half_spread"]
    return {"opt_entry": p0, "opt_exit": p1, "opt_ret_pct": 100 * (p1 - p0) / p0}


# --------------------------------------------------------------------------- full run
def run(dm: DayMatrix, p: dict, day_range: tuple[int, int] | None = None) -> pd.DataFrame:
    f = build_features(dm, p)
    sig = signal_matrix(dm, f, p)
    trades = first_signals(sig)
    if day_range is not None:
        trades = [t for t in trades if day_range[0] <= t[0] < day_range[1]]
    if not trades:
        return pd.DataFrame(columns=["date", "direction", "ret_pct", "R_atr"])
    d, k, s = (np.array(x) for x in zip(*trades))
    res = simulate(f, d, k, s, p)
    opt = options_overlay(f, d, res, s, p)
    df = pd.DataFrame({"date": dm.dates[d], "day": d, "signal_bar": k, "direction": s,
                       "side": np.where(s == 1, "calls", "puts"), **res, **opt})
    df["signal_time"] = [(pd.Timestamp("09:30") + pd.Timedelta(minutes=int(x) + 1)).strftime("%H:%M") for x in k]
    return df
