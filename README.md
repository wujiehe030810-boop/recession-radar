# Recession Radar

A live, self-updating dashboard that estimates the probability of a US recession over the next 12 months from the Treasury curve, credit spreads and the labor market.

**Live site:** https://wujiehe030810-boop.github.io/recession-radar/

## What it does

- **Out-of-sample recession model.** A logistic regression and a gradient-boosted tree model are re-trained every January since 1985 on data available at the time (walk-forward), and benchmarked against the NY Fed's term-spread probit and a climatology forecast with AUC, Brier score and Brier skill.
- **Yield-curve analytics.** Nelson–Siegel fit and instantaneous forward curve, market-implied policy path, and a PCA (level / slope / curvature) of ten years of daily Treasury moves, with last month's move decomposed by factor.
- **Inversion history.** Every 10Y–3M inversion since 1960 and the lead time to the next recession.
- **Credit, risk appetite and labor.** Baa and high-yield spreads, VIX, NFCI, the Sahm rule, unemployment and jobless claims.
- **Self-writing commentary.** The "Today's read" section is generated from the data on every rebuild.
- **Stress test.** Sliders and presets re-price the logistic model live in the browser.

## How it stays alive

`.github/workflows/refresh.yml` runs `scripts/build_data.py` twice each weekday (after the 8:30 ET data releases and after the US close). The script downloads ~30 FRED series, refits the models, writes `docs/data/dashboard.json`, commits it, and deploys `docs/` to GitHub Pages.

## Run locally

```bash
pip install -r requirements.txt
python scripts/build_data.py
python -m http.server 8000 --directory docs
```

Optional: set a free `FRED_API_KEY` (as an environment variable locally, or as a repository secret on GitHub) to use the official FRED API instead of the public CSV endpoint.

## Data

Federal Reserve Bank of St. Louis (FRED): Treasury constant-maturity yields, T-bill rates, Moody's Baa yields, ICE BofA high-yield OAS, VIX, Chicago Fed NFCI, unemployment, payrolls, initial claims, Sahm rule, breakevens, TIPS yields, NBER recession indicator.

For education only; not investment advice.
