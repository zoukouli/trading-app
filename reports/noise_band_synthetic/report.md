# QQQ opening range + noise band: backtest (synthetic random walk (5 years))

> **Synthetic data**: a random walk with no exploitable pattern. This run checks the machinery; a correct evaluation should find no edge.

- Sessions: 1,260 (2021-11-01 → 2026-08-28); data fingerprint `477fc429d1e6`
- Trades: 635 on 50% of days; calls 325, puts 310
- Costs: 0.01$ slippage + 0.000$ commission per share, each side
- Trailing rule fired on 0% of trades (literal 4 × 5-day ATR)
- Unit: % return on the QQQ position per trade (no leverage). There is no stop-loss in the posted rules.

## 1. Literal rules, QQQ shares, whole period

| Side | Trades | Win rate [95% CI] | Mean % per trade [95% CI] | Avg win / loss % | Profit factor | Max DD (% pts) | Longest losing streak | Random-entry p | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| Calls | 325 | 52.0% [46.6%–57.4%] | +0.019 [-0.127, +0.161] | +0.967 / -1.009 | 1.04 | 26.06 | 9 | 0.40 | OK |
| Puts | 310 | 49.0% [43.5%–54.6%] | +0.011 [-0.141, +0.160] | +1.022 / -0.962 | 1.02 | 29.49 | 11 | 0.33 | OK |
| Combined | 635 | 50.6% [46.7%–54.4%] | +0.015 [-0.090, +0.120] | +0.993 / -0.985 | 1.03 | 31.03 | 11 | 0.31 | OK |

![](equity_shares.png)

![](baseline.png)

## 2. By year

| year | trades | win_rate | mean_pct | total_pct | options_mean_pct |
|---|---|---|---|---|---|
| 2021 | 12 | 58.3% | +0.075 | +0.901 | +0.427 |
| 2022 | 127 | 48.0% | +0.032 | +4.104 | -3.711 |
| 2023 | 134 | 53.0% | +0.098 | +13.180 | -1.077 |
| 2024 | 142 | 51.4% | -0.024 | -3.401 | -3.636 |
| 2025 | 134 | 48.5% | -0.049 | -6.556 | -2.225 |
| 2026 | 86 | 51.2% | +0.014 | +1.164 | -1.989 |

## 3. First period vs holdout (split 2024-09-24)

Nothing was tuned on the first period, so both halves are honest out-of-sample tests of the posted rules. The split shows whether the result is stable over time.

**First period**

| Side | Trades | Win rate [95% CI] | Mean % per trade [95% CI] | Avg win / loss % | Profit factor | Max DD (% pts) | Longest losing streak | Random-entry p | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| Calls | 200 | 50.0% [43.1%–56.9%] | -0.043 [-0.221, +0.143] | +0.970 / -1.056 | 0.92 | 21.17 | 9 | – | OK |
| Puts | 180 | 52.2% [45.0%–59.4%] | +0.161 [-0.040, +0.362] | +1.119 / -0.885 | 1.38 | 7.25 | 5 | – | OK |
| Combined | 380 | 51.1% [46.0%–56.0%] | +0.054 [-0.082, +0.187] | +1.042 / -0.977 | 1.11 | 18.86 | 9 | – | OK |

**Holdout**

| Side | Trades | Win rate [95% CI] | Mean % per trade [95% CI] | Avg win / loss % | Profit factor | Max DD (% pts) | Longest losing streak | Random-entry p | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| Calls | 125 | 55.2% [46.5%–63.6%] | +0.116 [-0.125, +0.348] | +0.962 / -0.925 | 1.28 | 12.55 | 5 | 0.23 | OK |
| Puts | 130 | 44.6% [36.3%–53.2%] | -0.197 [-0.409, +0.026] | +0.867 / -1.054 | 0.66 | 29.49 | 11 | 0.91 | OK |
| Combined | 255 | 49.8% [43.7%–55.9%] | -0.043 [-0.209, +0.113] | +0.918 / -0.998 | 0.91 | 23.97 | 11 | 0.69 | OK |

## 4. Sensitivity to ambiguous rules (first period only)

| Variant | Trades | Mean % / trade | Win rate | Trail fired | Options approx. mean % |
|---|---|---|---|---|---|
| literal (4 ATR trail) | 380 | +0.054 | 51.1% | 0.0% | -2.299 |
| trail arms at 1 ATR | 380 | +0.059 | 51.1% | 0.8% | -2.147 |
| trail arms at 0.5 ATR | 380 | +0.060 | 52.6% | 11.3% | -2.321 |
| gap-adjusted bands | 322 | +0.070 | 52.2% | 0.0% | -1.830 |
| no VWAP filter | 380 | +0.054 | 51.1% | 0.0% | -2.299 |
| no opening-range filter | 575 | +0.082 | 49.9% | 0.0% | -2.187 |

Configurations evaluated on this dataset so far (ledger): **6**.

## 5. Options overlay (approximate)

Assumes an at-the-money option with 7 days to expiry, implied volatility = 1.1 × trailing 20-day realised volatility, constant through the day, and $0.03 half-spread each way. It ignores the volatility smile and intraday IV moves, so treat it as an order-of-magnitude illustration only.

| Side | Trades | Win rate [95% CI] | Mean % per trade [95% CI] | Avg win / loss % | Profit factor | Max DD (% pts) | Longest losing streak | Random-entry p | Evidence |
|---|---|---|---|---|---|---|---|---|---|
| Calls | 325 | 42.8% [37.5%–48.2%] | -2.115 [-6.440, +2.216] | +33.695 / -28.877 | 0.87 | 1242.48 | 10 | – | OK |
| Puts | 310 | 39.7% [34.4%–45.2%] | -2.931 [-7.229, +1.426] | +34.989 / -27.873 | 0.83 | 1255.65 | 14 | – | OK |
| Combined | 635 | 41.3% [37.5%–45.1%] | -2.513 [-5.592, +0.691] | +34.302 / -28.373 | 0.85 | 1957.11 | 11 | – | OK |

![](equity_options_approx.png)
