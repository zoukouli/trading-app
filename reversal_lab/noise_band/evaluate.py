"""Evaluation report for the QQQ noise-band strategy."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ..evaluation import plots
from ..evaluation.ledger import Ledger, data_fingerprint
from ..evaluation.metrics import summarize
from ..evaluation.report import _fmt, md_table
from .strategy import DEFAULTS, build_features, check_minutes, run, simulate, to_day_matrix

MIN_TRADES = 100

# Readings of the ambiguous rules, tested as labelled sensitivity checks (each is logged).
VARIANTS = {
    "literal (4 ATR trail)": {},
    "trail arms at 1 ATR": {"trail_activate_atr": 1.0},
    "trail arms at 0.5 ATR": {"trail_activate_atr": 0.5},
    "gap-adjusted bands": {"gap_adjust": True},
    "no VWAP filter": {"require_vwap": False},
    "no opening-range filter": {"require_range": False},
}


def _as_r_frame(t: pd.DataFrame, col: str = "ret_pct") -> pd.DataFrame:
    """Adapt to metrics.summarize, which expects an 'R' column: here R = % return per trade."""
    cost_pct = 100 * (t["gross"] - t["net"]) / t["entry_px"]
    return pd.DataFrame({"R": t[col].to_numpy(), "commission_R": cost_pct.to_numpy() if col == "ret_pct" else 0.0,
                         "slippage_R": 0.0,
                         "R_frictionless": (t[col] + cost_pct).to_numpy() if col == "ret_pct" else t[col].to_numpy()})


def stats_table(trades: pd.DataFrame, col: str = "ret_pct", base: dict | None = None) -> str:
    rows = []
    for name, sub in (("Calls", trades[trades["direction"] == 1]), ("Puts", trades[trades["direction"] == -1]),
                      ("Combined", trades)):
        s = summarize(_as_r_frame(sub, col), MIN_TRADES, 5000) if len(sub) else None
        if s is None:
            rows.append({"Side": name, "Trades": 0})
            continue
        b = (base or {}).get(name, {})
        rows.append({
            "Side": name, "Trades": s["trades"],
            "Win rate [95% CI]": f"{_fmt(s['win_rate'], 'pct')} [{_fmt(s['win_rate_ci_low'], 'pct')}–{_fmt(s['win_rate_ci_high'], 'pct')}]",
            "Mean % per trade [95% CI]": f"{s['expectancy_R']:+.3f} [{s['expectancy_ci_low']:+.3f}, {s['expectancy_ci_high']:+.3f}]",
            "Avg win / loss %": f"{_fmt(s['avg_win_R'], 'r')} / {_fmt(s['avg_loss_R'], 'r')}",
            "Profit factor": _fmt(s["profit_factor"]),
            "Max DD (% pts)": _fmt(s["max_drawdown_R"]),
            "Longest losing streak": s["longest_losing_streak"],
            "Random-entry p": _fmt(b.get("p_value")) if b else "–",
            "Evidence": "OK" if s["sufficient_evidence"] else "⚠ INSUFFICIENT",
        })
    return md_table(pd.DataFrame(rows))


def random_baseline(dm, p: dict, trades: pd.DataFrame, reps: int = 1000, seed: int = 42,
                    day_range: tuple[int, int] | None = None) -> np.ndarray:
    """Mean % return of ``reps`` random strategies: each real trade is paired with a trade in
    the same direction, entered at a random check time on a random eligible day, with the same
    exit rules and costs."""
    f = build_features(dm, p)
    elig = np.flatnonzero(np.isfinite(f.atr) & np.isfinite(f.sigma).all(axis=1))
    if day_range is not None:
        elig = elig[(elig >= day_range[0]) & (elig < day_range[1])]
    cm = check_minutes(p)
    rng = np.random.default_rng(seed)
    total = np.zeros(reps)
    for direction in trades["direction"].to_numpy():
        d = elig[rng.integers(0, len(elig), reps)]
        k = cm[rng.integers(0, len(cm), reps)]
        r = simulate(f, d, k, np.full(reps, direction), p)
        total += r["ret_pct"]
    return total / max(len(trades), 1)


def _baselines(dm, p, trades, reps, day_range=None) -> dict:
    out = {}
    for name, sub in (("Calls", trades[trades["direction"] == 1]), ("Puts", trades[trades["direction"] == -1]),
                      ("Combined", trades)):
        if len(sub) == 0:
            continue
        dist = random_baseline(dm, p, sub, reps, day_range=day_range)
        actual = float(sub["ret_pct"].mean())
        out[name] = {"dist": dist, "actual": actual,
                     "p_value": float((1 + (dist >= actual).sum()) / (1 + len(dist))),
                     "percentile": float((dist < actual).mean() * 100)}
    return out


def equity_plot(trades: pd.DataFrame, path: str, title: str, col: str = "ret_pct") -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=120, facecolor=plots.SURFACE)
    plots._style(ax, title, "Cumulative % (sum of per-trade returns)")
    ax.axhline(0, color=plots.TEXT2, linewidth=0.8)
    t = trades.sort_values("date")
    for name, d, color in (("Calls", 1, "#2a78d6"), ("Puts", -1, "#eb6834")):
        sub = t[t["direction"] == d]
        if len(sub):
            ax.plot(sub["date"], sub[col].cumsum(), color=color, linewidth=1.6, label=f"{name} (n={len(sub)})")
    ax.plot(t["date"], t[col].cumsum(), color=plots.COMBINED, linewidth=2.2, label=f"Combined (n={len(t)})")
    ax.legend(frameon=False, fontsize=8)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def full_report(bars: pd.DataFrame, out_dir: str | Path, source: str, ledger_path: str | Path,
                params: dict | None = None, reps: int = 1000, is_fraction: float = 0.6) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = copy.deepcopy(DEFAULTS)
    if params:
        p.update(params)
    dm = to_day_matrix(bars)
    fp = data_fingerprint(bars)
    ledger = Ledger(ledger_path)
    n = len(dm)
    cut = int(n * is_fraction)

    trades = run(dm, p)
    trades.to_csv(out / "trades.csv", index=False)
    ledger.record(data_fp=fp, segment="full_literal", strategy_hash="noise_band_literal", params={},
                  trades=len(trades), expectancy_R=float(trades["ret_pct"].mean()) if len(trades) else None)
    base = _baselines(dm, p, trades, reps)
    plots.baseline_hist(base["Combined"]["dist"], base["Combined"]["actual"], base["Combined"]["p_value"],
                        str(out / "baseline.png"), f"Random-entry baseline ({reps} reps): combined, % per trade")
    equity_plot(trades, str(out / "equity_shares.png"), "QQQ shares: literal rules, net of costs")
    equity_plot(trades, str(out / "equity_options_approx.png"),
                "Options overlay (APPROXIMATE Black-Scholes model)", col="opt_ret_pct")

    is_t = trades[trades["day"] < cut]
    oos_t = trades[trades["day"] >= cut]
    oos_base = _baselines(dm, p, oos_t, reps, day_range=(cut, n)) if len(oos_t) else {}

    # sensitivity variants on the first-period data only (the holdout stays clean)
    sens = []
    for name, ov in VARIANTS.items():
        pv = {**p, **ov}
        tv = run(dm, pv)
        tv_is = tv[tv["day"] < cut]
        ledger.record(data_fp=fp, segment="in_sample", strategy_hash=f"noise_band:{json.dumps(ov, sort_keys=True)}",
                      params=ov, trades=len(tv_is), expectancy_R=float(tv_is["ret_pct"].mean()) if len(tv_is) else None)
        sens.append({"Variant": name, "Trades": len(tv_is),
                     "Mean % / trade": _fmt(float(tv_is["ret_pct"].mean()), "r") if len(tv_is) else "–",
                     "Win rate": _fmt(float((tv_is["ret_pct"] > 0).mean()), "pct") if len(tv_is) else "–",
                     "Trail fired": _fmt(float(tv_is["trailed"].mean()), "pct") if len(tv_is) else "–",
                     "Options approx. mean %": _fmt(float(tv_is["opt_ret_pct"].mean()), "r") if len(tv_is) else "–"})
    ledger.record(data_fp=fp, segment="oos", strategy_hash="noise_band_literal", params={},
                  trades=len(oos_t), expectancy_R=float(oos_t["ret_pct"].mean()) if len(oos_t) else None)

    yearly = trades.assign(year=trades["date"].dt.year).groupby("year").agg(
        trades=("ret_pct", "size"), win_rate=("ret_pct", lambda x: (x > 0).mean()),
        mean_pct=("ret_pct", "mean"), total_pct=("ret_pct", "sum"), options_mean_pct=("opt_ret_pct", "mean"))
    yt = yearly.reset_index()
    yt["win_rate"] = yt["win_rate"].map(lambda v: _fmt(v, "pct"))
    for c in ("mean_pct", "total_pct", "options_mean_pct"):
        yt[c] = yt[c].map(lambda v: _fmt(float(v), "r"))

    comb = summarize(_as_r_frame(trades), MIN_TRADES, 5000)
    opt = summarize(_as_r_frame(trades, "opt_ret_pct"), MIN_TRADES, 5000)
    results = {"source": source, "days": n, "first_day": str(dm.dates[0].date()), "last_day": str(dm.dates[-1].date()),
               "trades": len(trades), "combined": comb, "options_approx": opt,
               "baseline_p": {k: v["p_value"] for k, v in base.items()},
               "oos_baseline_p": {k: v["p_value"] for k, v in oos_base.items()},
               "trail_fired_share": float(trades["trailed"].mean()) if len(trades) else None,
               "is_cut_date": str(dm.dates[cut].date())}
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))

    L = [f"# QQQ opening range + noise band: backtest ({source})\n"]
    if source.startswith("synthetic"):
        L.append("> **Synthetic data**: a random walk with no exploitable pattern. This run checks the machinery; "
                 "a correct evaluation should find no edge.\n")
    L.append(f"- Sessions: {n:,} ({dm.dates[0]:%Y-%m-%d} → {dm.dates[-1]:%Y-%m-%d}); data fingerprint `{fp}`")
    L.append(f"- Trades: {len(trades)} on {len(trades) / n:.0%} of days; calls {int((trades['direction'] == 1).sum())}, "
             f"puts {int((trades['direction'] == -1).sum())}")
    L.append(f"- Costs: {p['costs']['slippage_per_share']:.2f}$ slippage + {p['costs']['commission_per_share']:.3f}$ "
             "commission per share, each side")
    L.append(f"- Trailing rule fired on {results['trail_fired_share']:.0%} of trades (literal 4 × 5-day ATR)")
    L.append("- Unit: % return on the QQQ position per trade (no leverage). There is no stop-loss in the posted rules.\n")
    L.append("## 1. Literal rules, QQQ shares, whole period\n")
    L.append(stats_table(trades, base=base) + "\n")
    L.append("![](equity_shares.png)\n\n![](baseline.png)\n")
    L.append("## 2. By year\n")
    L.append(md_table(yt) + "\n")
    L.append(f"## 3. First period vs holdout (split {dm.dates[cut]:%Y-%m-%d})\n")
    L.append("Nothing was tuned on the first period, so both halves are honest out-of-sample tests of the posted "
             "rules. The split shows whether the result is stable over time.\n")
    L.append("**First period**\n\n" + stats_table(is_t) + "\n")
    L.append("**Holdout**\n\n" + stats_table(oos_t, base=oos_base) + "\n")
    L.append("## 4. Sensitivity to ambiguous rules (first period only)\n")
    L.append(md_table(pd.DataFrame(sens)) + "\n")
    L.append(f"Configurations evaluated on this dataset so far (ledger): **{ledger.combos_tried(fp)}**.\n")
    L.append("## 5. Options overlay (approximate)\n")
    L.append(f"Assumes an at-the-money option with {p['options']['dte_days']} days to expiry, implied volatility = "
             f"{p['options']['iv_mult']} × trailing 20-day realised volatility, constant through the day, and "
             f"${p['options']['half_spread']:.2f} half-spread each way. It ignores the volatility smile and "
             "intraday IV moves, so treat it as an order-of-magnitude illustration only.\n")
    L.append(stats_table(trades, col="opt_ret_pct") + "\n")
    L.append("![](equity_options_approx.png)\n")
    (out / "report.md").write_text("\n".join(L))
    return results
