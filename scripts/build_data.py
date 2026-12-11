import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "data" / "dashboard.json"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

TENORS = [("DGS1MO", 1 / 12, "1M"), ("DGS3MO", 0.25, "3M"), ("DGS6MO", 0.5, "6M"), ("DGS1", 1, "1Y"),
          ("DGS2", 2, "2Y"), ("DGS3", 3, "3Y"), ("DGS5", 5, "5Y"), ("DGS7", 7, "7Y"), ("DGS10", 10, "10Y"),
          ("DGS20", 20, "20Y"), ("DGS30", 30, "30Y")]

FEATURES = {
    "term": "10Y–3M spread, monthly avg (pp)",
    "term_min18": "Deepest 10Y–3M spread in past 18m (pp)",
    "credit": "Baa–10Y credit spread (pp)",
    "credit_chg6": "6-month change in Baa spread (pp)",
}

SHORT = {"term": "current term spread", "term_min18": "depth of the recent inversion",
         "credit": "credit spread", "credit_chg6": "recent change in credit spreads"}

SCENARIOS = [("1989-06", "Jun 1989 · before the 1990 recession"), ("2000-12", "Dec 2000 · before the 2001 recession"),
             ("2006-12", "Dec 2006 · inverted curve, 2008 ahead"), ("2007-10", "Oct 2007 · credit cracking"),
             ("2019-08", "Aug 2019 · brief inversion"), ("2023-06", "Jun 2023 · deep inversion, no recession")]

_cache = {}
API_KEY = os.environ.get("FRED_API_KEY", "").strip()
HEADERS = {"User-Agent": "recession-radar/1.0 (+https://github.com)"}


def _download(sid):
    if API_KEY:
        url = ("https://api.stlouisfed.org/fred/series/observations"
               f"?series_id={sid}&api_key={API_KEY}&file_type=json")
        obs = requests.get(url, timeout=90, headers=HEADERS).json()["observations"]
        df = pd.DataFrame(obs)[["date", "value"]]
    else:
        resp = requests.get(FRED_URL.format(sid), timeout=90, headers=HEADERS)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text), na_values=".")
    return pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                     index=pd.to_datetime(df.iloc[:, 0]), name=sid).dropna()


def fred(sid):
    if sid in _cache:
        return _cache[sid]
    last = None
    for attempt in range(5):
        try:
            _cache[sid] = _download(sid)
            return _cache[sid]
        except Exception as e:
            last = e
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"FRED download failed for {sid}: {last}")


ALL_SERIES = [s for s, _, _ in TENORS] + [
    "GS10", "DGS10", "TB3MS", "DTB3", "BAA", "BAA10Y", "FEDFUNDS", "DFF", "UNRATE", "PAYEMS", "USREC",
    "T10Y3M", "T10Y2Y", "VIXCLS", "NFCI", "BAMLH0A0HYM2", "SAHMREALTIME", "ICSA", "T10YIE", "DFII10"]


def prefetch():
    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(fred, dict.fromkeys(ALL_SERIES)))


def r(x, n=3):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return None
    return round(float(x), n)


def series_out(s, n=3):
    s = s.dropna()
    return {"d": [d.strftime("%Y-%m-%d") for d in s.index], "v": [r(v, n) for v in s.values]}


def weekly(s):
    return s.resample("W-FRI").last().dropna()


def pct_rank(s, x):
    s = s.dropna()
    return float((s < x).mean() * 100)


def recession_periods(usrec):
    periods, start = [], None
    for d, v in usrec.items():
        if v == 1 and start is None:
            start = d
        if v == 0 and start is not None:
            periods.append((start, prev))
            start = None
        prev = d
    if start is not None:
        periods.append((start, prev))
    return periods


# ---------------------------------------------------------------- yield curve

def ns_loadings(t, lam):
    x = lam * np.asarray(t, dtype=float)
    f1 = (1 - np.exp(-x)) / x
    return np.column_stack([np.ones_like(x), f1, f1 - np.exp(-x)])


def ns_fit(t, y):
    best = None
    for lam in np.linspace(0.15, 3.0, 300):
        X = ns_loadings(t, lam)
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        sse = float(((X @ b - y) ** 2).sum())
        if best is None or sse < best[0]:
            best = (sse, lam, b)
    sse, lam, b = best
    return lam, b, np.sqrt(sse / len(y))


def ns_forward(t, lam, b):
    t = np.asarray(t, dtype=float)
    e = np.exp(-lam * t)
    return b[0] + b[1] * e + b[2] * lam * t * e


def build_curve():
    curve = pd.concat([fred(s) for s, _, _ in TENORS], axis=1)
    curve.columns = [lab for _, _, lab in TENORS]
    full = curve.dropna()
    mats = np.array([m for _, m, _ in TENORS])
    last = full.index[-1]
    snaps = {}
    for key, days in [("today", 0), ("1m", 30), ("1y", 365)]:
        d = full.index[full.index <= last - pd.Timedelta(days=days)][-1]
        snaps[key] = {"date": d.strftime("%Y-%m-%d"), "y": [r(v) for v in full.loc[d].values]}

    y_now = full.loc[last].values
    lam, beta, rmse = ns_fit(mats, y_now)
    grid = np.round(np.concatenate([np.linspace(1 / 12, 2, 24), np.linspace(2.25, 30, 112)]), 4)
    fitted = ns_loadings(grid, lam) @ beta
    fwd = ns_forward(grid, lam, beta)

    pca_win = full[full.index >= last - pd.DateOffset(years=10)].drop(columns=["1M"])
    dy = pca_win.diff().dropna() * 100
    cov = np.cov(dy.values.T)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    vals, vecs = vals[order], vecs[:, order]
    labs = list(pca_win.columns)
    if vecs[:, 0].mean() < 0:
        vecs[:, 0] *= -1
    if vecs[labs.index("30Y"), 1] - vecs[labs.index("3M"), 1] < 0:
        vecs[:, 1] *= -1
    belly = vecs[labs.index("5Y"), 2] - 0.5 * (vecs[labs.index("3M"), 2] + vecs[labs.index("30Y"), 2])
    if belly < 0:
        vecs[:, 2] *= -1
    explained = vals / vals.sum()

    lv = pca_win * 100
    scores = (lv - lv.mean()).values @ vecs[:, :3]
    scores = pd.DataFrame(scores, index=lv.index, columns=["PC1", "PC2", "PC3"])
    proxies = pd.DataFrame({
        "PC1": pca_win[["3M", "2Y", "10Y"]].mean(axis=1),
        "PC2": pca_win["10Y"] - pca_win["3M"],
        "PC3": 2 * pca_win["2Y"] - pca_win["3M"] - pca_win["10Y"],
    })
    proxy_corr = {k: r(abs(scores[k].corr(proxies[k])), 3) for k in scores}

    d1m = pd.Timestamp(snaps["1m"]["date"])
    move = (pca_win.loc[last] - pca_win.loc[d1m]).values * 100
    s = move @ vecs[:, :3]
    i3, i30, i5 = labs.index("3M"), labs.index("30Y"), labs.index("5Y")
    decomposition = {
        "total_by_tenor": dict(zip(labs, [r(v, 1) for v in move])),
        "level_bp": r(s[0] * vecs[:, 0].mean(), 1),
        "slope_bp": r(s[1] * (vecs[i30, 1] - vecs[i3, 1]), 1),
        "curv_bp": r(s[2] * (vecs[i5, 2] - 0.5 * (vecs[i3, 2] + vecs[i30, 2])), 1),
        "explained": r(1 - np.sum((move - vecs[:, :3] @ s) ** 2) / max(np.sum(move ** 2), 1e-9), 3),
        "from": snaps["1m"]["date"], "to": last.strftime("%Y-%m-%d"),
    }

    sw = weekly(scores)
    return {
        "labels": [lab for _, _, lab in TENORS],
        "maturities": mats.tolist(),
        "snapshots": snaps,
        "ns": {"lambda": r(lam, 4), "beta": [r(b, 4) for b in beta], "rmse_bp": r(rmse * 100, 1),
               "grid": grid.tolist(), "fitted": [r(v, 4) for v in fitted], "forward": [r(v, 4) for v in fwd]},
        "pca": {"tenors": labs, "explained": [r(v, 4) for v in explained[:5]],
                "loadings": [[r(v, 4) for v in vecs[:, k]] for k in range(3)],
                "window": [pca_win.index[0].strftime("%Y-%m-%d"), last.strftime("%Y-%m-%d")],
                "scores": {"d": [d.strftime("%Y-%m-%d") for d in sw.index],
                           **{k: [r(v, 1) for v in sw[k].values] for k in sw}},
                "proxy_corr": proxy_corr},
        "decomposition": decomposition,
        "_full": full, "_lam": lam, "_beta": beta,
    }


# ---------------------------------------------------------------- recession model

def monthly_mean(s):
    return s.resample("MS").mean()


def build_features():
    gs10 = fred("GS10").combine_first(monthly_mean(fred("DGS10")))
    tb3 = fred("TB3MS").combine_first(monthly_mean(fred("DTB3")))
    baa = fred("BAA").combine_first(monthly_mean(fred("BAA10Y")) + monthly_mean(fred("DGS10")))
    ff = fred("FEDFUNDS").combine_first(monthly_mean(fred("DFF")))
    unrate, payems = fred("UNRATE"), fred("PAYEMS")

    today = pd.Timestamp.today().normalize().replace(day=1)
    idx = pd.date_range("1955-01-01", today, freq="MS")
    m = pd.DataFrame(index=idx)
    m["gs10"], m["tb3"], m["baa"], m["ff"] = gs10, tb3, baa, ff
    m["unrate"], m["payems"] = unrate, payems
    m[["unrate", "payems"]] = m[["unrate", "payems"]].ffill(limit=3)

    f = pd.DataFrame(index=idx)
    f["term"] = m["gs10"] - m["tb3"]
    f["term_min18"] = f["term"].rolling(18, min_periods=18).min()
    f["credit"] = m["baa"] - m["gs10"]
    f["credit_chg6"] = f["credit"] - f["credit"].shift(6)
    return f[list(FEATURES)], m


def make_models():
    logit = LogisticRegression(C=0.1, max_iter=2000)
    gbm = HistGradientBoostingClassifier(max_depth=2, learning_rate=0.03, max_iter=100,
                                         min_samples_leaf=60, l2_regularization=5.0, random_state=0)
    return logit, gbm


def build_model():
    feats, m = build_features()
    usrec = fred("USREC")
    usrec = usrec[usrec.index >= "1950-01-01"]
    rec = usrec.reindex(feats.index)
    last_rec = usrec.index[-1]
    fwd = pd.concat([usrec.shift(-k) for k in range(1, 13)], axis=1).max(axis=1, skipna=False)
    y = fwd.reindex(feats.index)
    y[feats.index > last_rec - pd.DateOffset(months=12)] = np.nan

    data = feats.copy()
    data["y"], data["rec"] = y, rec
    data = data[data.index >= "1960-01-01"]
    data = data.dropna(subset=list(FEATURES))
    last_feat = data.index[-1]

    def train_set(cutoff):
        t = data[(data.index <= cutoff) & data["y"].notna() & (data["rec"] == 0)]
        return t[list(FEATURES)].values, t["y"].values.astype(int)

    preds = pd.DataFrame(index=data.index, columns=["logit", "gbm"], dtype=float)
    years = range(1985, last_feat.year + 1)
    for yr in years:
        t0 = pd.Timestamp(f"{yr}-01-01")
        X, yy = train_set(t0 - pd.DateOffset(months=13))
        sc = StandardScaler().fit(X)
        logit, gbm = make_models()
        logit.fit(sc.transform(X), yy)
        gbm.fit(X, yy)
        block = data[(data.index >= t0) & (data.index < t0 + pd.DateOffset(years=1))]
        Xb = block[list(FEATURES)].values
        preds.loc[block.index, "logit"] = logit.predict_proba(sc.transform(Xb))[:, 1]
        preds.loc[block.index, "gbm"] = gbm.predict_proba(Xb)[:, 1]
    preds = preds.dropna()
    preds["ensemble"] = preds[["logit", "gbm"]].mean(axis=1)
    preds["probit"] = norm.cdf(-0.5333 - 0.6330 * data.loc[preds.index, "term"])

    ev = data.loc[preds.index]
    mask = ev["y"].notna() & (ev["rec"] == 0)
    yt = ev.loc[mask, "y"].astype(int)
    base = pd.Series(
        [data[(data.index <= d - pd.DateOffset(months=13)) & data["y"].notna() & (data["rec"] == 0)]["y"].mean()
         for d in yt.index], index=yt.index)
    windows = {"full": yt.index >= "1900", "pre2020": yt.index < "2020-01-01", "post2020": yt.index >= "2020-01-01"}
    scores = []
    for k, name in [("ensemble", "Ensemble (logit + GBM)"), ("logit", "Logistic regression"),
                    ("gbm", "Gradient-boosted trees"), ("probit", "NY Fed-style probit (spread only)"),
                    ("clim", "Climatology (historical base rate)")]:
        p = base if k == "clim" else preds.loc[mask, k]
        row = {"model": name}
        for w, wm in windows.items():
            yw, pw = yt[wm], p[wm]
            b = brier_score_loss(yw, pw)
            auc = roc_auc_score(yw, pw) if k != "clim" and yw.nunique() > 1 else None
            row[w] = {"auc": r(auc), "brier": r(b, 4), "bss": r(1 - b / brier_score_loss(yw, base[wm]), 3)}
        scores.append(row)
    score_windows = {w: [yt.index[wm][0].strftime("%Y-%m"), yt.index[wm][-1].strftime("%Y-%m"),
                         int(wm.sum()), int(yt[wm].sum())] for w, wm in windows.items()}

    X, yy = train_set(last_feat)
    sc = StandardScaler().fit(X)
    logit, gbm = make_models()
    logit.fit(sc.transform(X), yy)
    gbm.fit(X, yy)
    x_now = data.loc[last_feat, list(FEATURES)].values.astype(float)
    z_now = sc.transform(x_now.reshape(1, -1))[0]
    p_logit = float(logit.predict_proba(z_now.reshape(1, -1))[0, 1])
    p_gbm = float(gbm.predict_proba(x_now.reshape(1, -1))[0, 1])
    contrib = logit.coef_[0] * z_now

    hist_feats = data[list(FEATURES)]
    feature_rows = []
    for i, k in enumerate(FEATURES):
        feature_rows.append({
            "key": k, "label": FEATURES[k], "short": SHORT[k], "value": r(x_now[i]), "mean": r(sc.mean_[i]), "scale": r(sc.scale_[i], 4),
            "coef": r(logit.coef_[0][i], 4), "contrib": r(contrib[i], 3),
            "pctile": r(pct_rank(hist_feats[k], x_now[i]), 1),
            "min": r(np.nanpercentile(hist_feats[k], 1)), "max": r(np.nanpercentile(hist_feats[k], 99)),
        })

    p_now = (p_logit + p_gbm) / 2
    prev12 = preds["ensemble"].reindex([last_feat - pd.DateOffset(months=12)]).iloc[0]
    prev3 = preds["ensemble"].reindex([last_feat - pd.DateOffset(months=3)]).iloc[0]

    return {
        "as_of_month": last_feat.strftime("%Y-%m"),
        "last_label_month": data["y"].last_valid_index().strftime("%Y-%m"),
        "usrec_through": last_rec.strftime("%Y-%m"),
        "prob": {"ensemble": r(p_now, 4), "logit": r(p_logit, 4), "gbm": r(p_gbm, 4),
                 "probit": r(preds["probit"].iloc[-1], 4), "prev3": r(prev3, 4), "prev12": r(prev12, 4),
                 "base_rate": r(float(yy.mean()), 4)},
        "intercept": r(logit.intercept_[0], 4),
        "scenarios": [{"label": lab, "month": mo, "values": {k: r(data.loc[pd.Timestamp(mo + "-01"), k]) for k in FEATURES},
                       "p_hist": r(preds["ensemble"].get(pd.Timestamp(mo + "-01")), 3)}
                      for mo, lab in SCENARIOS if pd.Timestamp(mo + "-01") in data.index],
        "features": feature_rows,
        "history": {"d": [d.strftime("%Y-%m-%d") for d in preds.index],
                    **{k: [r(v, 4) for v in preds[k].values] for k in ["ensemble", "logit", "gbm", "probit"]}},
        "scores": scores,
        "score_windows": score_windows,
        "oos_window": [preds.index[0].strftime("%Y-%m"), yt.index[-1].strftime("%Y-%m")],
        "n_train": int(len(yy)), "n_pos": int(yy.sum()),
        "_term_monthly": data["term"], "_usrec": usrec,
    }


def inversion_episodes(term, usrec):
    neg = term < 0
    eps, start, gap, prev_neg = [], None, 0, None
    for d, v in neg.items():
        if v:
            if start is None:
                start = d
            prev_neg, gap = d, 0
        elif start is not None:
            gap += 1
            if gap > 3:
                eps.append((start, prev_neg))
                start = None
    if start is not None:
        eps.append((start, prev_neg))
    onsets = [p[0] for p in recession_periods(usrec)]
    out = []
    last_month = term.index[-1]
    for s, e in eps:
        span = term[s:e]
        if (span < 0).sum() < 3:
            continue
        nxt = next((o for o in onsets if o >= s - pd.DateOffset(months=2)), None)
        hit = nxt is not None and nxt <= s + pd.DateOffset(months=30)
        ongoing = e >= last_month - pd.DateOffset(months=1)
        out.append({
            "start": s.strftime("%Y-%m"), "end": None if ongoing else e.strftime("%Y-%m"),
            "months": int((span < 0).sum()), "min": r(span.min(), 2),
            "recession": nxt.strftime("%Y-%m") if hit else None,
            "lead_start": int((nxt.year - s.year) * 12 + nxt.month - s.month) if hit else None,
            "lead_end": int((nxt.year - e.year) * 12 + nxt.month - e.month) if hit else None,
            "since_start": int((last_month.year - s.year) * 12 + last_month.month - s.month),
            "since_end": int((last_month.year - e.year) * 12 + last_month.month - e.month),
        })
    return out


# ---------------------------------------------------------------- risk + labor

def build_markets(curve):
    t10y3m, t10y2y = fred("T10Y3M"), fred("T10Y2Y")
    baa, vix, nfci = fred("BAA10Y"), fred("VIXCLS"), fred("NFCI")
    hy, sahm, unrate = fred("BAMLH0A0HYM2"), fred("SAHMREALTIME"), fred("UNRATE")
    claims = fred("ICSA").rolling(4).mean().dropna()
    dff, be10, real10 = fred("DFF"), fred("T10YIE"), fred("DFII10")

    def latest(s):
        return s.index[-1].strftime("%Y-%m-%d"), float(s.iloc[-1])

    def chg(s, days):
        past = s[s.index <= s.index[-1] - pd.Timedelta(days=days)]
        return float(s.iloc[-1] - past.iloc[-1]) if len(past) else None

    since90 = lambda s: s[s.index >= "1990-01-01"]
    indicators = {}
    for key, s, label, unit, hist in [
        ("t10y3m", t10y3m, "10Y–3M spread", "pp", t10y3m),
        ("t10y2y", t10y2y, "10Y–2Y spread", "pp", t10y2y),
        ("baa", baa, "Baa–10Y credit spread", "pp", baa),
        ("hy", hy, "High-yield OAS", "pp", hy),
        ("vix", vix, "VIX", "", vix),
        ("nfci", nfci, "Chicago Fed NFCI", "", since90(nfci)),
        ("sahm", sahm, "Sahm rule (real-time)", "pp", sahm),
        ("unrate", unrate, "Unemployment rate", "%", unrate),
        ("claims", claims, "Initial claims, 4wk avg", "k", claims / 1000),
        ("dff", dff, "Effective fed funds", "%", dff),
        ("be10", be10, "10Y breakeven inflation", "%", be10),
        ("real10", real10, "10Y real yield (TIPS)", "%", real10),
    ]:
        s2 = s / 1000 if key == "claims" else s
        d, v = latest(s2)
        indicators[key] = {"label": label, "unit": unit, "date": d, "value": r(v),
                           "chg_1m": r(chg(s2, 30)), "chg_1y": r(chg(s2, 365)),
                           "pctile": r(pct_rank(hist, v), 1), "hist_start": hist.index[0].strftime("%Y")}

    full = curve["_full"]
    lam, beta = curve["_lam"], curve["_beta"]
    effr = float(dff.iloc[-1])
    f1, f2 = ns_forward([1.0, 2.0], lam, beta)
    y3m = float(full["3M"].iloc[-1])
    policy = {"effr": r(effr), "y3m": r(y3m), "y1y": r(full["1Y"].iloc[-1]), "y2y": r(full["2Y"].iloc[-1]),
              "fwd_1y": r(f1), "fwd_2y": r(f2), "implied_chg_12m_bp": r((f1 - effr) * 100, 0),
              "implied_chg_24m_bp": r((f2 - effr) * 100, 0)}

    hist = {
        "t10y3m": series_out(weekly(t10y3m), 2), "t10y2y": series_out(weekly(t10y2y), 2),
        "baa": series_out(weekly(baa), 2), "vix": series_out(weekly(vix), 1),
        "nfci": series_out(nfci[nfci.index >= "1990-01-01"], 3), "hy": series_out(hy, 2),
        "sahm": series_out(sahm, 2), "unrate": series_out(unrate, 1),
        "claims": series_out(weekly(claims / 1000), 0),
    }
    return indicators, policy, hist


# ---------------------------------------------------------------- narrative

def fmt_pp(x):
    return f"{x:+.2f} pp"


def narrative(model, ind, policy, curve, episodes):
    p = model["prob"]["ensemble"] * 100
    p12 = model["prob"]["prev12"] * 100 if model["prob"]["prev12"] is not None else None
    base = model["prob"]["base_rate"] * 100
    ratio = p / base
    if ratio < 0.75:
        tone = "below"
    elif ratio < 1.33:
        tone = "close to"
    else:
        tone = f"{ratio:.1f}× above"
    feats = sorted(model["features"], key=lambda f: f["contrib"])
    up = [f for f in feats[::-1] if f["contrib"] > 0.15][:2]
    down = [f for f in feats if f["contrib"] < -0.15][:2]

    paras = []
    s = (f"The model ensemble puts the probability that a US recession is under way within the next 12 months at "
         f"<b>{p:.0f}%</b>, {tone} the unconditional base rate of about {base:.0f}% for an expansion month.")
    if p12 is not None:
        direction = "up from" if p > p12 + 2 else ("down from" if p < p12 - 2 else "roughly unchanged from")
        s += f" That is {direction} {p12:.0f}% a year ago."
    if up:
        s += " The biggest upward pressure comes from " + " and ".join(
            f"the {f['short']} ({f['value']:+.2f} pp vs. a historical average of {f['mean']:+.2f})" for f in up) + "."
    if down:
        s += " Offsetting that: " + " and ".join(
            f"the {f['short']} ({f['value']:+.2f} pp vs. a historical average of {f['mean']:+.2f})" for f in down) + "."
    paras.append(s)

    t = ind["t10y3m"]
    cur = episodes[-1] if episodes else None
    s = f"The 10Y–3M Treasury spread stands at <b>{fmt_pp(t['value'])}</b>"
    if cur and cur["recession"] is None and cur["end"] is not None:
        hits = [e for e in episodes if e["lead_end"] is not None]
        med_start = int(np.median([e["lead_start"] for e in hits]))
        med_end = int(np.median([e["lead_end"] for e in hits]))
        max_end = max(e["lead_end"] for e in hits)
        longest = all(cur["months"] >= e["months"] for e in episodes)
        s += (f". The curve was inverted from {cur['start']} to {cur['end']} ({cur['months']} months, trough "
              f"{cur['min']:+.2f} pp) and has since re-steepened. In the {len(hits)} earlier inversions that were "
              f"followed by a recession, the downturn began a median {med_start} months after the inversion started, and "
              f"at most {max_end} months after the curve <i>un</i>-inverted (median {med_end}). "
              f"It has now been {cur['since_end']} months since un-inversion with no NBER recession")
        s += (", so the " + ("longest" if longest else "latest") + " inversion in the sample is, so far, a false alarm."
              if cur["since_end"] > max_end else ", still inside the historical window.")
    elif cur and cur["end"] is None:
        s += f", inverted since {cur['start']} (trough {cur['min']:+.2f} pp)."
    else:
        s += "."
    lvl, slp = curve["decomposition"]["level_bp"], curve["decomposition"]["slope_bp"]
    shape = ("bull" if lvl < 0 else "bear") + ("-steepened" if slp > 0 else "-flattened")
    s += (f" Over the past month the curve {shape}: the level factor moved {lvl:+.0f} bp and the slope factor "
          f"{slp:+.0f} bp (3M–30Y).")
    paras.append(s)

    chg = policy["implied_chg_12m_bp"]
    move = "cuts" if chg < 0 else "hikes"
    s = (f"Rates markets price the policy rate about <b>{abs(chg):.0f} bp of {move}</b> over the next year "
         f"(1-year Nelson–Siegel forward {policy['fwd_1y']:.2f}% vs. effective fed funds {policy['effr']:.2f}%; "
         f"≈{abs(chg) / 25:.1f} quarter-point moves, before any term premium).")
    gap = (policy["y3m"] - policy["effr"]) * 100
    if abs(gap) >= 15:
        s += (f" Even the 3-month bill ({policy['y3m']:.2f}%) trades {abs(gap):.0f} bp "
              f"{'above' if gap > 0 else 'below'} fed funds, so the very front end already leans "
              f"{'hawkish' if gap > 0 else 'dovish'}.")
    paras.append(s)

    c, v, h = ind["baa"], ind["vix"], ind["hy"]
    credit_tone = "tight" if c["pctile"] < 35 else ("normal" if c["pctile"] < 70 else "wide")
    vol_tone = "subdued" if v["pctile"] < 40 else ("near its long-run norm" if v["pctile"] < 75 else "elevated")
    s = (f"Credit spreads are {credit_tone}: the Baa–Treasury spread is {c['value']:.2f} pp "
         f"({c['pctile']:.0f}th percentile since {c['hist_start']}) and high-yield OAS is {h['value']:.2f} pp, so bond "
         f"investors are not pricing a default cycle. Equity volatility is {vol_tone} (VIX {v['value']:.1f}, "
         f"{v['pctile']:.0f}th percentile). ")
    sa, un, cl = ind["sahm"], ind["unrate"], ind["claims"]
    s += (f"In the labor market, unemployment is {un['value']:.1f}% ({un['chg_1y']:+.1f} pp y/y), the real-time Sahm "
          f"indicator is {sa['value']:.2f} pp (the rule triggers at 0.50), and initial claims average "
          f"{cl['value']:.0f}k.")
    paras.append(s)
    return paras


def main():
    prefetch()
    curve = build_curve()
    model = build_model()
    episodes = inversion_episodes(model["_term_monthly"], model["_usrec"])
    indicators, policy, hist = build_markets(curve)
    recs = [(a.strftime("%Y-%m-%d"), (b + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d"))
            for a, b in recession_periods(model["_usrec"]) if a.year >= 1955]
    out = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "curve": {k: v for k, v in curve.items() if not k.startswith("_")},
        "model": {k: v for k, v in model.items() if not k.startswith("_")},
        "episodes": episodes,
        "indicators": indicators,
        "policy": policy,
        "history": hist,
        "recessions": recs,
        "narrative": narrative(model, indicators, policy, curve, episodes),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e3:.0f} kB)")
    print(json.dumps({"prob": out["model"]["prob"], "scores": out["model"]["scores"]}, indent=1))
    for p in out["narrative"]:
        print("-", p)


if __name__ == "__main__":
    main()
