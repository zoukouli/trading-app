"""QQQ 1-minute data: Databento historical API, CSV files, or synthetic.

Databento (https://databento.com) authenticates with HTTP Basic auth: the API key
is the username and the password is empty. In a cloud session the key is stored
as a network secret and injected by the proxy, so this code sends no key itself
unless ``DATABENTO_API_KEY`` is set locally.

Dataset: ``XNAS.ITCH`` (Nasdaq TotalView), available since 2018. Its bars use
Nasdaq trades only, so prices match the consolidated tape closely, but volume
(and therefore VWAP) reflects Nasdaq volume only. ``EQUS.MINI`` or
``DBEQ.BASIC`` are consolidated alternatives with shorter history.
"""

from __future__ import annotations

import base64
import io
import json
import os
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://hist.databento.com/v0"


def _request(path: str, params: dict, timeout: int = 600) -> bytes:
    data = urllib.parse.urlencode(params).encode()
    req = urllib.request.Request(f"{API}/{path}", data=data, method="POST")
    key = os.environ.get("DATABENTO_API_KEY")
    if key:  # local use; in the cloud the proxy injects the credential
        req.add_header("Authorization", "Basic " + base64.b64encode(f"{key}:".encode()).decode())
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (fixed https host)
        return r.read()


def databento_params(symbol: str, start: str, end: str, dataset: str = "XNAS.ITCH") -> dict:
    return {"dataset": dataset, "symbols": symbol, "schema": "ohlcv-1m", "stype_in": "raw_symbol",
            "start": start, "end": end}


def databento_cost(symbol: str, start: str, end: str, dataset: str = "XNAS.ITCH") -> float:
    """US$ cost of the request (Databento's metadata.get_cost; free to call)."""
    return float(json.loads(_request("metadata.get_cost", databento_params(symbol, start, end, dataset))))


def parse_databento_csv(blob: bytes) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(blob))
    t = pd.to_datetime(raw["ts_event"], utc=True)
    df = pd.DataFrame({c: raw[c].astype(float) for c in ("open", "high", "low", "close", "volume")})
    df.index = pd.DatetimeIndex(t, name="time").as_unit("ns")
    return df.sort_index()


def download_databento(symbol: str = "QQQ", start: str = "2021-11-01", end: str = "2026-11-01",
                       out: str | Path = "data/raw/QQQ_1m_databento.csv", dataset: str = "XNAS.ITCH",
                       max_cost: float = 5.0) -> Path:
    """Check the cost, refuse above ``max_cost`` US$, then download year by year."""
    cost = databento_cost(symbol, start, end, dataset)
    print(f"Databento quoted cost: US${cost:.2f} for {symbol} {dataset} ohlcv-1m {start} -> {end}")
    if cost > max_cost:
        raise SystemExit(f"Cost US${cost:.2f} exceeds max_cost US${max_cost:.2f}; re-run with a higher --max-cost.")
    frames = []
    for a, b in zip(pd.date_range(start, end, freq="YS").union([pd.Timestamp(start), pd.Timestamp(end)])[:-1],
                    pd.date_range(start, end, freq="YS").union([pd.Timestamp(start), pd.Timestamp(end)])[1:]):
        params = {**databento_params(symbol, a.strftime("%Y-%m-%d"), b.strftime("%Y-%m-%d"), dataset),
                  "encoding": "csv", "pretty_px": "true", "pretty_ts": "true", "map_symbols": "true"}
        frames.append(parse_databento_csv(_request("timeseries.get_range", params)))
        print(f"  {a:%Y-%m-%d} -> {b:%Y-%m-%d}: {len(frames[-1]):,} bars")
    df = pd.concat(frames)
    df = df[~df.index.duplicated()].sort_index()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.reset_index().to_csv(out, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return out


def synthetic_qqq(years: float = 5, seed: int = 21, start_price: float = 300.0,
                  annual_vol: float = 0.25, start: str = "2021-11-01") -> pd.DataFrame:
    """Random-walk regular-hours 1-minute bars (no edge by construction)."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=int(252 * years))
    n = len(days) * 390
    per_min = annual_vol / np.sqrt(252 * 390)
    # day-level volatility regimes + U-shaped intraday seasonality + fat tails
    logv = np.zeros(len(days))
    eps = rng.normal(0, 0.12, len(days))
    for i in range(1, len(days)):  # mean-reverting volatility regimes (AR(1) in log-vol)
        logv[i] = 0.95 * logv[i - 1] + eps[i]
    day_vol = np.exp(logv)
    day_vol = day_vol / day_vol.mean()
    m = np.arange(390)
    season = 1 + 0.8 * np.exp(-m / 30) + 0.4 * np.exp(-(389 - m) / 30)
    sig = per_min * np.repeat(day_vol, 390) * np.tile(season / season.mean(), len(days))
    shocks = rng.standard_t(4, n) / np.sqrt(2)
    overnight = np.zeros(n)
    overnight[::390] = rng.normal(0, annual_vol / np.sqrt(252) * 0.5, len(days))
    lr = sig * shocks + overnight
    close = start_price * np.exp(np.cumsum(lr))
    open_ = close * np.exp(-sig * shocks)  # open = previous close inside a day; gap at 9:30
    wick = np.abs(rng.normal(0, 1, (2, n))) * sig * 0.5
    high = np.maximum(open_, close) * np.exp(wick[0])
    low = np.minimum(open_, close) * np.exp(-wick[1])
    vol = rng.lognormal(10, 0.4, n) * np.tile(season, len(days))
    idx = (pd.DatetimeIndex(np.repeat(days, 390)) + pd.Timedelta(hours=9, minutes=30)
           + pd.to_timedelta(np.tile(m, len(days)), unit="min"))
    idx = idx.tz_localize("America/New_York").tz_convert("UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close, "volume": vol},
                        index=pd.DatetimeIndex(idx, name="time"))
