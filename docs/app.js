(async function () {
  const D = await fetch("data/dashboard.json", { cache: "no-cache" }).then((r) => r.json());
  const $ = (id) => document.getElementById(id);
  const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
  const pct = (x, d = 0) => (x == null ? "–" : (x * 100).toFixed(d) + "%");
  const sgn = (x, d = 2) => (x == null ? "–" : (x >= 0 ? "+" : "−") + Math.abs(x).toFixed(d));
  const ord = (n) => { const s = ["th", "st", "nd", "rd"], v = Math.round(n) % 100; return Math.round(n) + (s[(v - 20) % 10] || s[v] || s[0]); };
  const fmtDate = (s) => new Date(s + (s.length === 7 ? "-01" : "") + "T00:00:00Z").toLocaleDateString("en-US", { year: "numeric", month: "short", day: s.length > 7 ? "numeric" : undefined, timeZone: "UTC" });
  const M = D.model, C = D.curve, I = D.indicators, P = D.policy;
  const charts = [];

  $("meta").innerHTML = `<span class="live">Live</span> &nbsp;Market data through ${fmtDate(I.t10y3m.date)} · model month ${fmtDate(M.as_of_month)} · rebuilt ${D.generated} from FRED`;

  $("hero-num").textContent = pct(M.prob.ensemble);
  const d3 = M.prob.ensemble - M.prob.prev3, d12 = M.prob.ensemble - M.prob.prev12;
  $("hero-sub").textContent = `Ensemble of logistic regression and gradient-boosted trees. ${d12 < 0 ? "Down" : "Up"} ${Math.abs(d12 * 100).toFixed(0)} percentage points from a year ago, ${d3 < 0 ? "down" : "up"} ${Math.abs(d3 * 100).toFixed(0)} over three months. Historical base rate: ${pct(M.prob.base_rate)}.`;
  $("hero-side").innerHTML = [
    ["Logistic regression", pct(M.prob.logit)],
    ["Boosted trees", pct(M.prob.gbm)],
    ["NY Fed-style probit", pct(M.prob.probit)],
    ["Priced policy move, 12m", `${sgn(P.implied_chg_12m_bp, 0)} bp`],
  ].map(([l, v]) => `<div class="mini"><div class="l">${l}</div><div class="v">${v}</div></div>`).join("");

  const icon = { good: '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4.5" fill="currentColor"/></svg>',
    warning: '<svg viewBox="0 0 10 10"><path d="M5 .5 9.7 9.5H.3Z" fill="currentColor"/></svg>',
    critical: '<svg viewBox="0 0 10 10"><rect x=".5" y=".5" width="9" height="9" fill="currentColor"/></svg>',
    neutral: '<svg viewBox="0 0 10 10"><circle cx="5" cy="5" r="4" fill="none" stroke="currentColor" stroke-width="1.5"/></svg>' };
  const status = (cls, label) => `<span class="status ${cls}">${icon[cls]}${label}</span>`;
  const tileDefs = [
    ["t10y3m", "10Y–3M spread", (v) => `${sgn(v)} pp`, (v) => v < 0 ? ["critical", "Inverted"] : v < 0.5 ? ["warning", "Flat"] : ["good", "Positively sloped"]],
    ["t10y2y", "10Y–2Y spread", (v) => `${sgn(v)} pp`, (v) => v < 0 ? ["critical", "Inverted"] : v < 0.5 ? ["warning", "Flat"] : ["good", "Positively sloped"]],
    ["baa", "Baa–10Y credit spread", (v) => `${v.toFixed(2)} pp`, (v, p) => p < 50 ? ["good", "Tight"] : p < 85 ? ["warning", "Widening"] : ["critical", "Stressed"]],
    ["hy", "High-yield OAS", (v) => `${v.toFixed(2)} pp`, (v) => v < 4.5 ? ["good", "Tight"] : v < 6.5 ? ["warning", "Widening"] : ["critical", "Stressed"], true],
    ["vix", "VIX", (v) => v.toFixed(1), (v) => v < 20 ? ["good", "Calm"] : v < 30 ? ["warning", "Elevated"] : ["critical", "Stress"]],
    ["sahm", "Sahm rule, real-time", (v) => `${v.toFixed(2)} pp`, (v) => v < 0.3 ? ["good", "Below trigger"] : v < 0.5 ? ["warning", "Approaching 0.50"] : ["critical", "Triggered"]],
    ["unrate", "Unemployment rate", (v) => `${v.toFixed(1)}%`, () => ["neutral", "Context"]],
    ["claims", "Initial claims, 4-wk avg", (v) => `${v.toFixed(0)}k`, (v) => v < 260 ? ["good", "Low"] : v < 320 ? ["warning", "Rising"] : ["critical", "Recessionary"]],
  ];
  $("tiles").innerHTML = tileDefs.map(([k, label, f, st, shortHist]) => {
    const x = I[k], [cls, sl] = st(x.value, x.pctile);
    const chg = x.chg_1y == null ? "" : `${sgn(x.chg_1y, k === "claims" ? 0 : 2)} vs 1y ago`;
    const ctx = shortHist ? "history since 2023 only" : `${ord(x.pctile)} pctile since ${x.hist_start}`;
    return `<div class="tile"><span class="l">${label}</span><span class="v">${f(x.value)}</span><span class="d">${chg} · ${ctx}</span>${status(cls, sl)}</div>`;
  }).join("");

  $("narrative").innerHTML = D.narrative.map((p) => `<p>${p}</p>`).join("");

  function baseLayout(extra = {}) {
    const grid = css("--grid"), txt = css("--text-secondary");
    return Object.assign({
      paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
      font: { family: css("--sans"), size: 12, color: txt },
      margin: { l: 48, r: 16, t: 12, b: 36 },
      hovermode: "x unified",
      hoverlabel: { bgcolor: css("--surface-1"), bordercolor: css("--rule"), font: { color: css("--text-primary") } },
      xaxis: { gridcolor: grid, linecolor: css("--rule"), zeroline: false, showspikes: false },
      yaxis: { gridcolor: grid, linecolor: css("--rule"), zerolinecolor: css("--rule"), zeroline: true },
      legend: { orientation: "h", x: 0, y: 1.1, font: { color: css("--text-primary") } },
      showlegend: true,
    }, extra);
  }
  const recShapes = (from) => D.recessions.filter((r) => r[1] >= from).map((r) => ({
    type: "rect", xref: "x", yref: "paper", x0: r[0], x1: r[1], y0: 0, y1: 1, fillcolor: css("--recession"), line: { width: 0 }, layer: "below" }));
  const line = (x, y, name, color, extra = {}) => Object.assign({ x, y, name, type: "scatter", mode: "lines", line: { color, width: 2 }, hovertemplate: "%{y}<extra>" + name + "</extra>" }, extra);
  const config = { displayModeBar: false, responsive: true };
  function draw(id, build) { charts.push([id, build]); Plotly.newPlot(id, ...build(), config); }

  // 01 model history
  const H = M.history;
  const seriesDefs = { ensemble: ["Ensemble", "--series-1"], probit: ["NY Fed-style probit", "--series-2"], logit: ["Logistic", "--series-3"], gbm: ["Boosted trees", "--series-4"] };
  const visible = new Set(["ensemble", "probit"]);
  const probChart = () => [
    Object.keys(seriesDefs).filter((k) => visible.has(k)).map((k) => line(H.d, H[k].map((v) => v * 100), seriesDefs[k][0], css(seriesDefs[k][1]), { hovertemplate: "%{y:.0f}%<extra>" + seriesDefs[k][0] + "</extra>" })),
    baseLayout({ shapes: recShapes(H.d[0]), yaxis: { range: [0, 100], ticksuffix: "%", gridcolor: css("--grid"), zeroline: false } }),
  ];
  draw("ch-prob", probChart);
  document.querySelectorAll("[data-series]").forEach((cb) => cb.addEventListener("change", () => {
    cb.checked ? visible.add(cb.dataset.series) : visible.delete(cb.dataset.series);
    Plotly.react("ch-prob", ...probChart(), config);
  }));

  function scoreTable(w) {
    const rows = M.scores.map((s, i) => `<tr class="${i === 0 ? "hl" : ""}"><td>${s.model}</td><td>${s[w].auc == null ? "–" : s[w].auc.toFixed(3)}</td><td>${s[w].brier.toFixed(3)}</td><td>${sgn(s[w].bss, 2)}</td></tr>`).join("");
    $("score-table").innerHTML = `<thead><tr><th>Model</th><th>AUC ↑</th><th>Brier ↓</th><th>Brier skill ↑</th></tr></thead><tbody>${rows}</tbody>`;
    const [a, b, n, pos] = M.score_windows[w];
    $("score-caption").textContent = `${fmtDate(a)} – ${fmtDate(b)}: ${n} expansion months, ${pos} of them followed by a recession within 12 months. Labels end 12 months before the latest NBER data (${fmtDate(M.usrec_through)}).`;
  }
  scoreTable("full");
  document.querySelectorAll("#score-tabs button").forEach((b) => b.addEventListener("click", () => {
    document.querySelectorAll("#score-tabs button").forEach((x) => x.setAttribute("aria-selected", x === b));
    scoreTable(b.dataset.w);
  }));

  const F = M.features;
  draw("ch-contrib", () => [[{
    type: "bar", orientation: "h", y: F.map((f) => f.label), x: F.map((f) => f.contrib),
    marker: { color: F.map((f) => (f.contrib >= 0 ? css("--pos") : css("--neg"))) },
    customdata: F.map((f) => [f.value, f.pctile]),
    hovertemplate: "%{y}<br>Value %{customdata[0]:.2f} (%{customdata[1]:.0f}th pctile)<br>Log-odds %{x:+.2f}<extra></extra>",
  }], baseLayout({ showlegend: false, hovermode: "closest", margin: { l: 10, r: 16, t: 8, b: 40 },
    xaxis: { gridcolor: css("--grid"), zerolinecolor: css("--text-tertiary"), zeroline: true, title: { text: "log-odds contribution" } },
    yaxis: { automargin: true, gridcolor: "rgba(0,0,0,0)" } })]);

  const pre = M.scores[0].pre2020, post = M.scores[0].post2020, prb = M.scores[3];
  const peak = H.d.reduce((m, d, i) => (d >= "2022-01" && H.ensemble[i] > m.v ? { d, v: H.ensemble[i] } : m), { d: null, v: -1 });
  const last = D.episodes[D.episodes.length - 1];
  if (last && !last.recession && last.start >= "2022") $("insight-model").innerHTML = `<p><b>What the scorecard says.</b> From 1985 to 2019 the ensemble ranked months well (AUC ${pre.auc.toFixed(2)}) and was better calibrated than both the spread-only probit (Brier ${pre.brier.toFixed(3)} vs ${prb.pre2020.brier.toFixed(3)}) and the base rate (Brier skill ${sgn(pre.bss)}). Since 2020 it has been wrong in an instructive way: the 2022–24 inversion pushed it to ${pct(peak.v)} in ${fmtDate(peak.d.slice(0, 7))}, and no recession followed.</p>
  <p><b>Why it missed.</b> Every past inversion was a reliable signal because the Fed was tightening into an economy with little slack. In 2022–24 the curve inverted because the Fed hiked from zero against a large pandemic-era cushion of household savings and fixed-rate debt; the transmission that turns inversion into recession was muted. The sample has no prior example of that regime, so a model trained on history over-weights it. The probit's lower confidence made it look better on Brier, not smarter.</p>`;

  // stress test
  const sliders = $("sliders");
  const state = {};
  F.forEach((f) => {
    state[f.key] = f.value;
    const step = 0.01;
    sliders.insertAdjacentHTML("beforeend", `<div class="slider"><label for="sl-${f.key}">${f.label}</label><input type="range" id="sl-${f.key}" min="${Math.min(f.min, f.value)}" max="${Math.max(f.max, f.value)}" step="${step}" value="${f.value}"><output id="out-${f.key}">${f.value.toFixed(2)}</output></div>`);
  });
  const logitProb = (s) => 1 / (1 + Math.exp(-(M.intercept + F.reduce((a, f) => a + f.coef * (s[f.key] - f.mean) / f.scale, 0))));
  const base = logitProb(state);
  function refresh() {
    F.forEach((f) => { $("sl-" + f.key).value = state[f.key]; $("out-" + f.key).textContent = sgn(state[f.key]); });
    const p = logitProb(state);
    $("stress-num").textContent = pct(p);
    $("stress-base").textContent = `Today: ${pct(base)} · change ${sgn((p - base) * 100, 0)} pts`;
  }
  F.forEach((f) => $("sl-" + f.key).addEventListener("input", (e) => { state[f.key] = +e.target.value; refresh(); }));
  const now = Object.fromEntries(F.map((f) => [f.key, f.value]));
  const presets = [
    ["Today", {}],
    ["Curve re-inverts to −0.5 pp", { term: -0.5, term_min18: Math.min(now.term_min18, -0.5) }],
    ["Credit shock: Baa +1 pp in 6 months", { credit: now.credit + 1, credit_chg6: 1 }],
  ].concat(M.scenarios.map((sc) => [sc.label, sc.values]));
  $("presets").innerHTML = presets.map(([n], i) => `<button data-i="${i}">${n}</button>`).join("");
  $("presets").addEventListener("click", (e) => {
    const b = e.target.closest("button"); if (!b) return;
    Object.assign(state, now, presets[+b.dataset.i][1]); refresh();
  });
  refresh();

  // 02 curve
  const S = C.snapshots, mats = C.maturities;
  draw("ch-curve", () => [[
    line(mats, S["1y"].y, `1 year ago (${S["1y"].date})`, css("--text-tertiary"), { mode: "lines+markers", marker: { size: 8 }, line: { width: 1.5, color: css("--text-tertiary") } }),
    line(mats, S["1m"].y, `1 month ago (${S["1m"].date})`, css("--series-2"), { mode: "lines+markers", marker: { size: 8 } }),
    line(C.ns.grid, C.ns.fitted, "Nelson–Siegel fit", css("--series-1"), { line: { width: 2, color: css("--series-1") }, hoverinfo: "skip", hovertemplate: null }),
    line(C.ns.grid, C.ns.forward, "NS instantaneous forward", css("--series-1"), { line: { width: 2, dash: "dash", color: css("--series-1") }, hovertemplate: "%{y:.2f}%<extra>NS forward</extra>" }),
    line(mats, S.today.y, `Today (${S.today.date})`, css("--series-1"), { mode: "markers", marker: { size: 10, color: css("--series-1"), line: { color: css("--surface-1"), width: 2 } }, hovertemplate: "%{y:.2f}%<extra>Today</extra>" }),
  ], baseLayout({ hovermode: "closest", xaxis: { type: "log", tickvals: mats, ticktext: C.labels, gridcolor: css("--grid"), linecolor: css("--rule") }, yaxis: { ticksuffix: "%", gridcolor: css("--grid"), zeroline: false }, legend: { orientation: "h", y: -0.2, x: 0 } })]);

  const policyRows = [
    ["Effective fed funds", `${P.effr.toFixed(2)}%`],
    ["3-month bill", `${P.y3m.toFixed(2)}%`],
    ["NS forward, 1y ahead", `${P.fwd_1y.toFixed(2)}%`],
    ["NS forward, 2y ahead", `${P.fwd_2y.toFixed(2)}%`],
    ["Priced move, next 12m", `${sgn(P.implied_chg_12m_bp, 0)} bp`],
    ["Priced move, next 24m", `${sgn(P.implied_chg_24m_bp, 0)} bp`],
  ];
  $("policy-table").innerHTML = `<caption>Market-implied policy path</caption><tbody>${policyRows.map(([a, b]) => `<tr><td>${a}</td><td>${b}</td></tr>`).join("")}</tbody>`;
  const [b0, b1, b2] = C.ns.beta;
  $("ns-table").innerHTML = `<caption>Nelson–Siegel factors today</caption><tbody>
    <tr><td>Level β₀ (long-run yield)</td><td>${b0.toFixed(2)}%</td></tr>
    <tr><td>Slope β₁ (short − long)</td><td>${sgn(b1)} pp</td></tr>
    <tr><td>Curvature β₂ (hump)</td><td>${sgn(b2)} pp</td></tr>
    <tr><td>Decay λ</td><td>${C.ns.lambda.toFixed(3)}</td></tr>
    <tr><td>Fit RMSE</td><td>${C.ns.rmse_bp.toFixed(1)} bp</td></tr></tbody>`;

  // 03 PCA
  const pc = C.pca, ex = pc.explained;
  $("pca-intro").innerHTML = `Over ${pc.window[0].slice(0, 4)}–${pc.window[1].slice(0, 4)}, three factors explain ${((ex[0] + ex[1] + ex[2]) * 100).toFixed(1)}% of daily Treasury moves: a <b>level</b> shift (${(ex[0] * 100).toFixed(1)}%), a <b>slope</b> twist (${(ex[1] * 100).toFixed(1)}%) and a <b>curvature</b> bend (${(ex[2] * 100).toFixed(1)}%). PCA is the linear special case of an autoencoder: it compresses ten yields into three numbers with minimal reconstruction error. The PC1 and PC2 scores correlate ${pc.proxy_corr.PC1.toFixed(2)} and ${pc.proxy_corr.PC2.toFixed(2)} with the textbook level (average yield) and slope (10Y–3M) proxies.`;
  const pcNames = ["PC1 · level", "PC2 · slope", "PC3 · curvature"], pcCols = ["--series-1", "--series-2", "--series-3"];
  draw("ch-loadings", () => [pc.loadings.map((l, k) => line(pc.tenors, l, pcNames[k], css(pcCols[k]), { mode: "lines+markers", marker: { size: 8 }, hovertemplate: "%{y:.2f}<extra>" + pcNames[k] + "</extra>" })),
    baseLayout({ xaxis: { type: "category", gridcolor: css("--grid") }, legend: { orientation: "h", y: 1.12, x: 0 } })]);
  const mv = C.decomposition, mvT = Object.keys(mv.total_by_tenor), mvV = Object.values(mv.total_by_tenor);
  draw("ch-move", () => [[{ type: "bar", x: mvT, y: mvV, marker: { color: mvV.map((v) => (v >= 0 ? css("--pos") : css("--neg"))) }, hovertemplate: "%{x}: %{y:+.0f} bp<extra></extra>" }],
    baseLayout({ showlegend: false, hovermode: "closest", xaxis: { type: "category", gridcolor: "rgba(0,0,0,0)" }, yaxis: { ticksuffix: " bp", gridcolor: css("--grid"), zerolinecolor: css("--text-tertiary") }, bargap: 0.35 })]);
  $("move-caption").textContent = `${mv.from} → ${mv.to}. Level ${sgn(mv.level_bp, 0)} bp, slope (3M–30Y) ${sgn(mv.slope_bp, 0)} bp, curvature ${sgn(mv.curv_bp, 0)} bp; three factors capture ${(mv.explained * 100).toFixed(0)}% of the move. Red = yields up.`;
  draw("ch-scores", () => [["PC1", "PC2", "PC3"].map((k, i) => line(pc.scores.d, pc.scores[k], pcNames[i], css(pcCols[i]), { hovertemplate: "%{y:.0f}<extra>" + pcNames[i] + "</extra>" })),
    baseLayout({ yaxis: { gridcolor: css("--grid"), zerolinecolor: css("--rule") } })]);

  // 04 spreads + episodes
  const Hs = D.history;
  draw("ch-spreads", () => [[
    line(Hs.t10y3m.d, Hs.t10y3m.v, "10Y–3M", css("--series-1"), { line: { width: 1.5, color: css("--series-1") }, hovertemplate: "%{y:.2f} pp<extra>10Y–3M</extra>" }),
    line(Hs.t10y2y.d, Hs.t10y2y.v, "10Y–2Y", css("--series-2"), { line: { width: 1.5, color: css("--series-2") }, hovertemplate: "%{y:.2f} pp<extra>10Y–2Y</extra>" }),
  ], baseLayout({ shapes: recShapes("1976"), yaxis: { ticksuffix: " pp", gridcolor: css("--grid"), zerolinecolor: css("--text-tertiary"), zerolinewidth: 1.5 } })]);
  const E = D.episodes;
  const leadEnd = (e) => (e.lead_end != null ? e.lead_end : e.since_end < 120 ? `${e.since_end}, no recession yet` : "–");
  $("episodes").innerHTML = `<thead><tr><th>Inversion</th><th>Months inverted</th><th>Trough</th><th>Next recession</th><th>Lead from start</th><th>Lead from un-inversion</th></tr></thead><tbody>${E.map((e) => `<tr class="${e.recession ? "" : "hl"}"><td>${e.start} → ${e.end || "ongoing"}</td><td>${e.months}</td><td>${sgn(e.min)} pp</td><td>${e.recession || (e.since_end > 30 ? "none" : "none yet")}</td><td>${e.lead_start ?? "–"}</td><td>${leadEnd(e)}</td></tr>`).join("")}</tbody>`;

  // 05/06 small multiples
  function multiples(target, defs) {
    $(target).classList.add(defs.length === 4 ? "two" : "three");
    $(target).innerHTML = defs.map(([id, title, sub]) => `<div><h3>${title}</h3><p class="sub">${sub}</p><div class="chart" id="${id}"></div></div>`).join("");
    defs.forEach(([id, title, , s, unit, from, ref, yx]) => {
      const d = s.d.filter((x) => x >= from), v = s.v.slice(s.d.length - d.length);
      draw(id, () => [[line(d, v, title, css("--series-1"), { line: { width: 1.5, color: css("--series-1") }, hovertemplate: `%{y}${unit}<extra></extra>` })],
        baseLayout({ showlegend: false, margin: { l: 44, r: 12, t: 8, b: 28 }, shapes: recShapes(from).concat(ref == null ? [] : [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: ref, y1: ref, line: { color: css("--critical"), width: 1, dash: "dot" } }]),
          yaxis: Object.assign({ gridcolor: css("--grid"), zeroline: false }, yx || {}) })]);
    });
  }
  multiples("credit-multiples", [
    ["ch-baa", "Baa–10Y corporate spread", `Latest ${I.baa.value.toFixed(2)} pp · ${ord(I.baa.pctile)} percentile since 1986`, Hs.baa, " pp", "1986"],
    ["ch-hy", "High-yield OAS", `Latest ${I.hy.value.toFixed(2)} pp · FRED history limited to 3 years`, Hs.hy, " pp", "2023"],
    ["ch-vix", "VIX", `Latest ${I.vix.value.toFixed(1)} · ${ord(I.vix.pctile)} percentile since 1990`, Hs.vix, "", "1990"],
    ["ch-nfci", "Chicago Fed financial conditions (NFCI)", `Latest ${sgn(I.nfci.value)} · below zero = looser than average`, Hs.nfci, "", "1990", 0],
  ]);
  multiples("labor-multiples", [
    ["ch-sahm", "Sahm rule recession indicator", `Latest ${I.sahm.value.toFixed(2)} pp · dotted line = 0.50 trigger`, Hs.sahm, " pp", "1960", 0.5],
    ["ch-un", "Unemployment rate", `Latest ${I.unrate.value.toFixed(1)}% · ${sgn(I.unrate.chg_1y, 1)} pp over 12 months`, Hs.unrate, "%", "1960"],
    ["ch-claims", "Initial jobless claims, 4-week avg", `Latest ${I.claims.value.toFixed(0)}k · thousands, log scale`, Hs.claims, "k", "1990", null, { type: "log", tickvals: [200, 300, 500, 1000, 2000, 5000] }],
  ]);

  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", () => charts.forEach(([id, build]) => Plotly.react(id, ...build(), config)));
})().catch((err) => {
  document.getElementById("meta").textContent = "Could not load data: " + err;
  console.error(err);
});
