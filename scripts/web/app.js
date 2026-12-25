/* JARVIS web app. Plain JS; charts by TradingView Lightweight Charts. */
"use strict";
const $ = id => document.getElementById(id);
const TOKEN = document.querySelector('meta[name="jv-token"]').content;
const esc = t => String(t ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nf2 = new Intl.NumberFormat(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const money = x => x == null || isNaN(x) ? "—" : (x < 0 ? "−$" : "$") + nf2.format(Math.abs(x));
const num = (x, d = 2) => x == null || isNaN(x) ? "—" : Number(x).toFixed(d);
const pct = (x, d = 2) => x == null || isNaN(x) ? "—" : (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x * 100).toFixed(d) + "%";
const arrow = x => x == null ? "" : x > 0 ? "▲ " : x < 0 ? "▼ " : "";
const tone = x => !x ? "" : x > 0 ? "up" : "down";
const signed = (x, f) => (x > 0 ? "+" : x < 0 ? "−" : "") + f(Math.abs(x));
const ago = t => { if (!t) return ""; const s = Date.now() / 1000 - t; return s < 3600 ? Math.max(1, Math.round(s / 60)) + "m" : s < 86400 ? Math.round(s / 3600) + "h" : Math.round(s / 86400) + "d"; };
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const SERIES = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#9085e9"];
/* Connection state: the service worker answers from its saved copy when the PC
   cannot be reached, and marks the response. Say so, loudly, with the age. */
const conn = { offlineSince: null, lastOk: null };
/* "updated 22:09:31", amber when older than 3 min: a frozen number is visible even online. */
function asOf(ts) {
  if (!ts) return "";
  const t = new Date(ts), age = (Date.now() - t.getTime()) / 60000;
  const txt = "updated " + t.toLocaleTimeString([], { hour: "numeric", minute: "2-digit", second: "2-digit" });
  return age > 3 ? `<span style="color:var(--warn)">${txt} (${Math.round(age)} min ago)</span>` : txt;
}
function showConn() {
  const el = document.getElementById("offlinebar"); if (!el) return;
  if (!conn.offlineSince) { el.hidden = true; return; }
  el.hidden = false;
  el.innerHTML = `<b>Can't reach JARVIS on your PC</b> since ${new Date(conn.offlineSince).toLocaleTimeString()}: the numbers below are SAVED copies${conn.savedAt ? ` from ${esc(conn.savedAt)}` : ""}, not live. Check that the PC is on and awake and that Tailscale is connected on this device.`;
}
async function api(path) {
  let r;
  try { r = await fetch(path, { cache: "no-store" }); }
  catch (e) { if (!conn.offlineSince) conn.offlineSince = Date.now(); showConn(); throw e; }
  const saved = r.headers.get("X-JARVIS-Offline");
  if (saved) { if (!conn.offlineSince) conn.offlineSince = Date.now(); conn.savedAt = saved === "unknown" ? null : new Date(saved).toLocaleString(); }
  else if (path.startsWith("/api/")) { conn.offlineSince = null; conn.lastOk = Date.now(); }
  showConn();
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}
function post(url, body) { return fetch(url, { method: "POST", headers: { "Content-Type": "application/json", "X-JARVIS-Token": TOKEN }, body: JSON.stringify(body) }); }
function toast(t) { const el = $("toast"); el.textContent = t; el.hidden = false; clearTimeout(toast.t); toast.t = setTimeout(() => el.hidden = true, 2600); }
function setLive(ok) { $("livedot").className = "dot" + (ok ? "" : " off"); }

/* ------------------------------------------------------------ theme, clock, market status */
(function theme() {
  let t = "dark"; try { t = localStorage.getItem("jv-theme") || "dark"; } catch (e) {}
  document.documentElement.dataset.theme = t;
  $("themetoggle").onclick = () => {
    t = t === "dark" ? "light" : "dark"; document.documentElement.dataset.theme = t;
    try { localStorage.setItem("jv-theme", t); } catch (e) {}
    Charts.retheme();
  };
})();
function etParts() {
  const p = Object.fromEntries(new Intl.DateTimeFormat("en-US", { timeZone: "America/New_York", weekday: "short", hour: "numeric", minute: "numeric", second: "numeric", hour12: false }).formatToParts(new Date()).map(x => [x.type, x.value]));
  return { wd: p.weekday, h: +p.hour % 24, m: +p.minute, s: +p.second };
}
function tickClock() {
  const { wd, h, m } = etParts(); const mins = h * 60 + m, open = 570, close = 960;
  const weekday = !["Sat", "Sun"].includes(wd), isOpen = weekday && mins >= open && mins < close;
  $("clock").textContent = new Date().toLocaleTimeString("en-US", { timeZone: "America/New_York", hour: "2-digit", minute: "2-digit" }) + " ET";
  const pill = $("mktpill");
  if (isOpen) { const left = close - mins; pill.textContent = `Market open · closes in ${Math.floor(left / 60)}h ${left % 60}m`; pill.className = "pill open"; }
  else { pill.textContent = weekday && mins < open ? `Pre-market · opens in ${Math.floor((open - mins) / 60)}h ${(open - mins) % 60}m` : "Market closed"; pill.className = "pill closed"; }
  return isOpen;
}
tickClock(); setInterval(tickClock, 15000);

/* ------------------------------------------------------------ router */
const VIEWS = ["overview", "markets", "news", "screener", "chats", "map", "real", "paper", "backtest", "research", "controls", "symbol"];
let view = "overview", symbol = null;
function go(v, sym) {
  if (!VIEWS.includes(v)) v = "overview";
  view = v; if (sym) symbol = sym.toUpperCase();
  VIEWS.forEach(x => $("v-" + x).hidden = x !== v);
  document.querySelectorAll(".side a").forEach(a => a.classList.toggle("on", a.dataset.view === v));
  $("side").classList.remove("open");
  const hash = v === "symbol" ? "#symbol/" + symbol : "#" + v;
  if (location.hash !== hash) history.replaceState(null, "", hash);
  try { if (v !== "symbol") localStorage.setItem("jv-view", v); } catch (e) {}
  window.scrollTo(0, 0); refresh(true);
}
document.querySelectorAll(".side a").forEach(a => a.onclick = () => go(a.dataset.view));
document.querySelectorAll("[data-go]").forEach(a => a.onclick = () => go(a.dataset.go));
$("navtoggle").onclick = () => $("side").classList.toggle("open");
/* Phone gestures: swipe right to open the menu, swipe left (or tap outside) to close.
   Ignored when the swipe starts on a chart or a sideways-scrolling table/strip, so
   panning those still works. */
(function swipeMenu() {
  const mobile = window.matchMedia("(max-width: 860px)");
  let x0 = null, y0 = 0, t0 = 0;
  function scrollsSideways(el) {
    for (; el && el !== document.body; el = el.parentElement) {
      if (el.classList && el.classList.contains("chart")) return true;
      if (el.scrollWidth > el.clientWidth + 2 && /(auto|scroll)/.test(getComputedStyle(el).overflowX)) return true;
    }
    return false;
  }
  document.addEventListener("touchstart", e => {
    x0 = null;
    if (!mobile.matches || e.touches.length !== 1) return;
    const side = $("side"), open = side.classList.contains("open");
    if (!open && scrollsSideways(e.target)) return;
    x0 = e.touches[0].clientX; y0 = e.touches[0].clientY; t0 = Date.now();
  }, { passive: true });
  document.addEventListener("touchend", e => {
    if (x0 === null) return;
    const t = e.changedTouches[0], dx = t.clientX - x0, dy = t.clientY - y0;
    x0 = null;
    if (Date.now() - t0 > 800 || Math.abs(dx) < 60 || Math.abs(dy) > Math.abs(dx) * 0.6) return;
    $("side").classList.toggle("open", dx > 0);
  }, { passive: true });
  document.addEventListener("click", e => {
    const side = $("side");
    if (mobile.matches && side.classList.contains("open") && !side.contains(e.target) && !$("navtoggle").contains(e.target))
      side.classList.remove("open");
  });
})();
$("searchform").onsubmit = e => { e.preventDefault(); const s = $("search").value.trim().toUpperCase(); if (s) { $("search").value = ""; $("search").blur(); go("symbol", s); } };
document.addEventListener("click", e => { const t = e.target.closest("[data-sym]"); if (t) { e.preventDefault(); go("symbol", t.dataset.sym); } });

/* ------------------------------------------------------------ charts */
const Charts = (() => {
  const all = new Set();
  function opts() {
    return {
      // Logo off to keep it off the plot; TradingView is credited in the sidebar,
      // which is what the library's attribution notice asks for.
      layout: { background: { type: "solid", color: "transparent" }, textColor: css("--muted"), fontFamily: "Inter, sans-serif", fontSize: 11, attributionLogo: false },
      grid: { vertLines: { visible: false }, horzLines: { color: css("--line") } },
      rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.12, bottom: 0.06 } },
      timeScale: { borderVisible: false, timeVisible: true, secondsVisible: false },
      crosshair: { mode: 1, vertLine: { color: css("--line-2"), labelBackgroundColor: css("--panel-2") }, horzLine: { color: css("--line-2"), labelBackgroundColor: css("--panel-2") } },
      handleScroll: false, handleScale: false, autoSize: true,
    };
  }
  function create(el) { const c = LightweightCharts.createChart(el, opts()); all.add(c); return c; }
  function retheme() { all.forEach(c => c.applyOptions(opts())); }
  return { create, retheme, remove: c => { all.delete(c); c.remove(); } };
})();
const localTime = t => t - new Date(t * 1000).getTimezoneOffset() * 60;  // charts draw UTC; shift to local

/** A live price chart for one symbol with a range toggle. 1D shows a baseline
 *  at the prior close (green above, red below); longer ranges an area coloured
 *  by the move over the range. Live quotes extend the last point. */
class PriceChart {
  constructor(el, sym, rng, onHeader) { this.el = el; this.sym = sym; this.rng = rng; this.onHeader = onHeader; this.chart = null; this.series = null; this.base = null; }
  async load(rng) {
    if (rng) this.rng = rng;
    let d; try { d = await api(`/api/bars?symbol=${encodeURIComponent(this.sym)}&range=${this.rng}`); } catch (e) { this.el.innerHTML = `<div class="err">chart unavailable</div>`; return; }
    if (!this.chart) {
      this.el.innerHTML = `<div class="legend"></div>`;
      this.chart = Charts.create(this.el);
      this.chart.subscribeCrosshairMove(p => {
        const lg = this.el.querySelector(".legend"); if (!lg) return;
        if (!p || !p.time || !this.series) { lg.textContent = ""; return; }
        const v = p.seriesData.get(this.series); if (!v) return;
        const when = new Date((p.time + new Date(p.time * 1000).getTimezoneOffset() * 60) * 1000);
        lg.textContent = `${money(v.value)}  ·  ${this.rng === "1D" || this.rng === "5D" ? when.toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : when.toLocaleDateString()}`;
      });
    }
    if (this.series) { this.chart.removeSeries(this.series); this.series = null; }
    const pts = (d.bars || []).map(b => ({ time: localTime(b.t), value: b.c }));
    this.base = d.baseline ?? (pts[0] || {}).value;
    const last = (pts[pts.length - 1] || {}).value;
    const upColor = css("--up"), downColor = css("--down");
    if (this.rng === "1D" && this.base) {
      this.series = this.chart.addBaselineSeries({ baseValue: { type: "price", price: this.base }, lineWidth: 2,
        topLineColor: upColor, topFillColor1: upColor + "55", topFillColor2: upColor + "08",
        bottomLineColor: downColor, bottomFillColor1: downColor + "08", bottomFillColor2: downColor + "55", priceLineVisible: false });
    } else {
      const c = last >= this.base ? upColor : downColor;
      this.series = this.chart.addAreaSeries({ lineColor: c, topColor: c + "50", bottomColor: c + "05", lineWidth: 2, priceLineVisible: false });
    }
    this.series.setData(pts);
    this.chart.timeScale().fitContent();
    this.last = last; this.header();
  }
  live(price) {
    if (!this.series || price == null) return;
    if (this.rng === "1D") {
      const minute = Math.floor(Date.now() / 60000) * 60;
      try { this.series.update({ time: localTime(minute), value: price }); } catch (e) {}
    }
    this.last = price; this.header();
  }
  header() { if (this.onHeader) this.onHeader(this.last, this.base); }
}

/* ------------------------------------------------------------ ticker tape */
let tapeSyms = [], heldSyms = new Set(), lastQuotes = {};
async function loadTape() {
  try { tapeSyms = (await api("/api/tape")).symbols; } catch (e) { tapeSyms = ["SPY", "QQQ", "IWM"]; }
}
async function tickTape() {
  const syms = [...new Set([...tapeSyms, ...heldSyms])].slice(0, 40);
  try {
    const q = (await api("/api/quotes?symbols=" + syms.join(","))).quotes; lastQuotes = { ...lastQuotes, ...q }; setLive(true);
    const item = s => { const x = q[s]; if (!x) return ""; return `<span class="tk" data-sym="${esc(s)}"><b>${esc(s)}</b><span class="num">${num(x.price)}</span><span class="num ${tone(x.pct)}">${arrow(x.pct)}${pct(x.pct)}</span></span>`; };
    const html = syms.map(item).join("");
    $("tape").innerHTML = html + html;  // doubled for a seamless loop
  } catch (e) { setLive(false); }
}

/* ------------------------------------------------------------ overview */
const OV = [{ s: "SPY", n: "S&P 500" }, { s: "QQQ", n: "Nasdaq 100" }, { s: "IWM", n: "Russell 2000" }];
const ovCharts = {};
function buildOverview() {
  $("ovcharts").innerHTML = OV.map(o => `<div class="card chartcard" id="cc-${o.s}">
    <div class="sym"><div><span class="name">${o.n}</span><span class="tick">${o.s}</span></div>
    <div class="seg" data-s="${o.s}">${["1D", "5D", "1M", "6M", "1Y", "5Y"].map(r => `<button data-r="${r}" class="${r === "1D" ? "on" : ""}">${r}</button>`).join("")}</div></div>
    <div class="price mono" id="px-${o.s}"><span class="skeleton" style="display:inline-block;width:120px">&nbsp;</span></div>
    <div class="chg mono" id="ch-${o.s}"></div><div class="chart" id="ch-el-${o.s}"></div></div>`).join("");
  OV.forEach(o => {
    const pc = new PriceChart($("ch-el-" + o.s), o.s, "1D", (last, base) => {
      $("px-" + o.s).textContent = money(last);
      const c = last != null && base ? last / base - 1 : null;
      $("ch-" + o.s).innerHTML = `<span class="${tone(c)}">${arrow(c)}${last != null && base ? signed(last - base, v => nf2.format(v)) : ""} (${pct(c)})</span> <span class="muted small">${pc.rng === "1D" ? "today" : pc.rng}</span>`;
    });
    ovCharts[o.s] = pc; pc.load();
  });
  document.querySelectorAll("#ovcharts .seg").forEach(seg => seg.onclick = e => {
    const b = e.target.closest("button"); if (!b) return;
    seg.querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b));
    ovCharts[seg.dataset.s].load(b.dataset.r);
  });
}
let heatPeriod = "day", sectorData = null, moversKind = "gainers", marketData = null;
function heatColor(v, scale) {
  if (v == null) return css("--neutral-cell");
  const t = Math.max(-1, Math.min(1, v / scale)), a = Math.abs(t);
  const mix = (c1, c2, w) => { const p = x => [1, 3, 5].map(i => parseInt(x.slice(i, i + 2), 16)); const A = p(c1), B = p(c2); return "rgb(" + A.map((v2, i) => Math.round(v2 + (B[i] - v2) * w)).join(",") + ")"; };
  return mix(css("--neutral-cell"), t >= 0 ? css("--up") : css("--down"), 0.25 + 0.75 * a);
}
function renderHeat() {
  if (!sectorData) return;
  const scale = { day: 0.02, month: 0.08, ytd: 0.25, year: 0.35 }[heatPeriod];
  const rows = [...sectorData.sectors].sort((a, b) => (b[heatPeriod] ?? -9) - (a[heatPeriod] ?? -9));
  $("heat").innerHTML = rows.map(r => `<div class="cell" data-sym="${r.symbol}" style="background:${heatColor(r[heatPeriod], scale)}" title="${esc(r.name)} (${r.symbol})">
    <span class="n">${esc(r.name)}</span><span class="p">${arrow(r[heatPeriod])}${pct(r[heatPeriod], 1)}</span><span class="s">${r.symbol}</span></div>`).join("");
}
$("heatseg").onclick = e => { const b = e.target.closest("button"); if (!b) return; heatPeriod = b.dataset.p; $("heatseg").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); renderHeat(); };
function renderMovers() {
  const mv = (marketData || {}).movers || {}, rows = mv[moversKind] || [];
  $("ovmovers").innerHTML = `<div class="tablewrap"><table class="t"><tbody>${rows.slice(0, 10).map(r => `<tr><td class="sym" data-sym="${esc(r.symbol)}">${esc(r.symbol)}</td><td class="muted" style="max-width:190px;overflow:hidden;text-overflow:ellipsis">${esc(r.name || "")}</td><td class="r">${money(r.price)}</td><td class="r ${tone(r.change_pct)}">${r.change_pct == null ? "—" : arrow(r.change_pct) + signed(r.change_pct, v => v.toFixed(2)) + "%"}</td></tr>`).join("") || `<tr><td class="muted">unavailable</td></tr>`}</tbody></table></div>`;
}
$("moverseg").onclick = e => { const b = e.target.closest("button"); if (!b) return; moversKind = b.dataset.k; $("moverseg").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); renderMovers(); };
const kpi = (k, v, s, cls = "") => `<div class="kpi"><div class="k">${k}</div><div class="v ${cls}">${v}</div>${s ? `<div class="s">${s}</div>` : ""}</div>`;
let realData = null, paperData = null, macroData = null, mnews = null;
function renderOvKpis() {
  const r = realData || {}, p = paperData || {}, m = macroData ? Object.fromEntries(macroData.macro.map(x => [x.series, x])) : {};
  const ms = (mnews || {}).macro_sentiment;
  const pr = p.start_value ? p.value / p.start_value - 1 : null;
  $("ovkpis").innerHTML =
    kpi("Real money", money(r.total), r.day != null ? `<span class="${tone(r.day)}">${arrow(r.day)}${money(r.day)} today</span>` : "") +
    kpi("Paper book", money(p.value), pr != null ? `<span class="${tone(pr)}">${arrow(pr)}${pct(pr)} since start</span>` : "") +
    kpi("VIX", m.VIXCLS ? num(m.VIXCLS.value) : "—", m.VIXCLS ? `${signed(m.VIXCLS.chg_1m || 0, v => v.toFixed(2))} vs 1m` : "") +
    kpi("10-year yield", m.DGS10 ? num(m.DGS10.value) + "%" : "—", m.T10Y2Y ? `curve ${num(m.T10Y2Y.value)}pp` : "") +
    kpi("News sentiment", ms && ms.score != null ? (ms.score > 0.15 ? "Bullish" : ms.score < -0.15 ? "Bearish" : "Neutral") : "—", ms && ms.score != null ? `score ${num(ms.score)} · ${ms.articles} macro articles` : "", ms && ms.score > 0.15 ? "up" : ms && ms.score < -0.15 ? "down" : "");
}
function newsItem(n) {
  const syms = (n.symbols || []).slice(0, 4).map(s => `<span class="chip" data-sym="${esc(s)}">${esc(s)}</span>`).join("");
  const sv = n.sentiment, st = sv == null ? "" : `<span class="chip ${sv > 0.15 ? "up" : sv < -0.15 ? "down" : ""}">${sv > 0.15 ? "▲ bullish" : sv < -0.15 ? "▼ bearish" : "neutral"}</span>`;
  return `<div class="news"><div>${syms}${st}<a href="${esc(n.url)}" target="_blank" rel="noopener">${esc(n.headline)}</a></div><span class="age">${ago(n.time)}</span>
    <div class="meta">${esc(n.source)}${(n.providers || []).length > 1 ? " · via " + esc(n.providers.join(", ")) : ""}</div>${n.summary ? `<div class="sum">${esc(n.summary.slice(0, 240))}${n.summary.length > 240 ? "…" : ""}</div>` : ""}</div>`;
}

/* ------------------------------------------------------------ markets */
function spark(vals) {
  if (!vals || vals.length < 2) return "";
  const lo = Math.min(...vals), hi = Math.max(...vals), W = 200, H = 34, r = hi - lo || 1;
  const pts = vals.map((v, i) => `${(i / (vals.length - 1) * W).toFixed(1)},${(H - 3 - (v - lo) / r * (H - 6)).toFixed(1)}`).join(" ");
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="trend"><polyline points="${pts}" fill="none" stroke="${css("--accent")}" stroke-width="2" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}
function renderMacro() {
  if (!macroData) return;
  $("macro").innerHTML = macroData.macro.map(m => m.error ? `<div class="mcell"><div class="k">${esc(m.label)}</div><div class="err">${esc(m.error)}</div></div>` :
    `<div class="mcell" title="${esc(m.label)} · FRED ${esc(m.series)} · as of ${esc(m.date)}"><div class="k">${esc(m.label)}</div>
     <div class="v">${m.unit === "$" ? "$" : ""}${num(m.value)}${m.unit === "%" ? "%" : m.unit === "pp" ? "pp" : ""}</div>
     <div class="d">1m ${m.chg_1m == null ? "—" : signed(m.chg_1m, v => v.toFixed(2))} · 1y ${m.chg_1y == null ? "—" : signed(m.chg_1y, v => v.toFixed(2))} · ${esc(m.date)}</div>${spark(m.spark)}</div>`).join("");
}
function renderMarkets() {
  const s = marketData || {}, t = s.spy_trend || {}, rg = s.regime || {}, m = macroData ? Object.fromEntries(macroData.macro.map(x => [x.series, x])) : {};
  $("mkpis").innerHTML = kpi("Market regime", esc(rg.label || "—"), rg.exposure != null ? `exposure ×${rg.exposure} · confidence ${Math.round((rg.confidence || 0) * 100)}%` : "") +
    kpi("SPY 200-day filter", t.distance == null ? "—" : t.distance > 0 ? "Invested" : "Cash", t.distance == null ? "" : `<span class="${tone(t.distance)}">${pct(t.distance)}</span> vs 200-day`, tone(t.distance)) +
    kpi("Fed funds", m.DFF ? num(m.DFF.value) + "%" : "—", m.DFF ? `${signed(m.DFF.chg_1y || 0, v => v.toFixed(2))} vs 1y` : "") +
    kpi("Inflation (CPI YoY)", m.CPIAUCSL ? num(m.CPIAUCSL.value) + "%" : "—", m.UNRATE ? `unemployment ${num(m.UNRATE.value)}%` : "");
  $("regime").innerHTML = rg.error ? `<div class="err">${esc(rg.error)}</div>` : `<ul style="margin:0 0 0 18px;color:var(--ink-2)">${(rg.rationale || []).map(r => `<li>${esc(r)}</li>`).join("")}</ul>`;
  const er = s.earnings || {};
  $("earn").innerHTML = er.error ? `<div class="err">${esc(er.error)}</div>` : (er.held || []).length ? `<table class="t"><tbody>${er.held.map(e => `<tr><td class="sym" data-sym="${esc(e.symbol)}">${esc(e.symbol)}</td><td>${esc(e.date)}</td><td class="r">EPS est ${e.eps_est ?? "—"}</td></tr>`).join("")}</tbody></table>` : `<div class="muted">None of your holdings report in the next 14 days. (The free earnings feed lists ${er.count || 0} companies, so it may be incomplete.)</div>`;
  const a = s.apex || {};
  $("apexasof").textContent = a.as_of ? `scan ${new Date(a.as_of).toLocaleString()} · ${a.scored} scored` : "";
  $("apex").innerHTML = (a.top || []).map((r, i) => `<tr><td class="muted">${i + 1}</td><td class="sym" data-sym="${esc(r.symbol)}">${esc(r.symbol)}${r.flag ? ` <span class="chip down" title="Share count covers one share class: market cap understated, so value ratios and conviction are inflated">⚠ share class</span>` : ""}</td><td class="muted">${esc(r.sector || "")}</td><td class="r">${num(r.conviction, 3)}</td><td><div class="bar fill"><i style="width:${Math.round(r.conviction * 100)}%"></i></div></td><td>${(a.held || []).includes(r.symbol) ? "●" : ""}</td></tr>`).join("");
  const ds = s.data_sources || {};
  $("sources").innerHTML = `<table class="t"><thead><tr><th>Provider</th><th>Status</th><th class="r">Today</th><th class="r">Daily limit</th><th class="r">Last minute</th><th class="r">Per minute</th></tr></thead><tbody>${Object.entries(ds).map(([k, u]) => `<tr><td>${esc(k)}</td><td class="${u.enabled ? "up" : "muted"}">${u.enabled ? "● connected" : "○ no key"}</td><td class="r">${u.today}</td><td class="r">${u.per_day ?? "—"}</td><td class="r">${u.last_minute}</td><td class="r">${u.per_minute ?? "—"}</td></tr>`).join("")}</tbody></table>`;
}

/* ------------------------------------------------------------ news */
let newsMode = "market", hnews = null;
function renderNews() {
  const f = $("nfilter").value.trim().toLowerCase(), src = newsMode === "market" ? mnews : hnews;
  if (!src) { $("newslist").innerHTML = `<div class="skeleton" style="height:120px"></div>`; return; }
  const items = (newsMode === "market" ? src.items : src.holdings) || [];
  const ok = n => !f || (n.symbols || []).join(" ").toLowerCase().includes(f) || (n.headline || "").toLowerCase().includes(f);
  const shown = items.filter(ok);
  $("newslist").innerHTML = shown.slice(0, 120).map(newsItem).join("") || `<div class="muted">No headlines match.</div>`;
  const sc = shown.map(n => n.sentiment).filter(v => v != null), avg = sc.length ? sc.reduce((a, b) => a + b, 0) / sc.length : null;
  const ms = (mnews || {}).macro_sentiment;
  $("newskpis").innerHTML = kpi("Headlines", shown.length, newsMode === "market" ? "market-wide, last 2 days" : "your holdings, last 4 days") +
    (sc.length < 10 ? kpi("Average sentiment", "—", `only ${sc.length} stories scored; too few to call`) :
      kpi("Average sentiment", avg > 0.15 ? "Bullish" : avg < -0.15 ? "Bearish" : "Neutral", `${num(avg)} across ${sc.length} scored`, avg > 0.15 ? "up" : avg < -0.15 ? "down" : "")) +
    (newsMode === "market" && ms ? kpi("Macro tone", ms.score == null ? "—" : ms.score > 0.15 ? "Bullish" : ms.score < -0.15 ? "Bearish" : "Neutral", `economy & Fed coverage · ${ms.articles} articles`) : "");
  $("newssrc").textContent = "Sources: " + ((src.providers_used || []).join(", ") || "—") + (Object.keys(src.unavailable || {}).length ? " · unavailable: " + Object.entries(src.unavailable).map(([k, v]) => `${k} (${String(v).replace(/^\w+: /, "")})`).join(", ") : "");
}
$("newsseg").onclick = e => { const b = e.target.closest("button"); if (!b) return; newsMode = b.dataset.n; $("newsseg").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); renderNews(); refresh(true); };
$("nfilter").oninput = renderNews;

/* ------------------------------------------------------------ real money */
const prevCell = {};
function flash(key, val, td) { const p = prevCell[key]; if (p != null && val != null && p !== val) td.classList.add(val > p ? "flash-up" : "flash-down"); prevCell[key] = val; }
function renderReal() {
  const s = realData || {};
  $("rkpis").innerHTML = kpi("Total real value", money(s.total), asOf(s.ts)) + kpi("Today", `<span class="${tone(s.day)}">${arrow(s.day)}${money(s.day)}</span>`) +
    kpi("Unrealised P&L", `<span class="${tone(s.unrealized)}">${money(s.unrealized)}</span>`) + kpi("Accounts", (s.accounts || []).length, s.ts ? "updated " + new Date(s.ts).toLocaleTimeString() : "");
  $("rnotes").innerHTML = (s.notes || []).concat(s.error ? [s.error] : []).map(n => `<div class="verdict warn small">${esc(n)}</div>`).join("");
  $("raccts").innerHTML = (s.accounts || []).map(a => `<div class="card acct"><div class="accthead"><div><h3>${esc(a.broker)} · ${esc(a.name || "")} <span class="muted">${esc(a.number)}</span></h3>
     <div class="muted small">cash ${money(a.cash)}${a.broker === "Fidelity" && a.as_of ? " · holdings as of " + new Date(a.as_of).toLocaleString() : ""}${a.note ? " · " + esc(a.note) : ""}</div></div><div class="v">${money(a.value)}</div></div>
    <div class="tablewrap"><table class="t"><thead><tr><th>Symbol</th><th class="r">Shares</th><th class="r">Avg cost</th><th class="r">Price</th><th class="r">Today</th><th class="r">Value</th><th class="r">P&L</th><th class="r">P&L %</th></tr></thead><tbody>
    ${a.positions.map(p => `<tr><td class="sym" data-sym="${esc(p.symbol)}">${esc(p.symbol)}${p.live ? "" : ` <span class="muted small">(broker px)</span>`}</td><td class="r">${Number(p.qty).toLocaleString(undefined, { maximumFractionDigits: 4 })}</td><td class="r">${money(p.cost)}</td><td class="r" data-f="${esc(a.number + p.symbol)}" data-v="${p.price}">${money(p.price)}</td><td class="r ${tone(p.day_pct)}">${arrow(p.day_pct)}${pct(p.day_pct)}</td><td class="r">${money(p.value)}</td><td class="r ${tone(p.pnl)}">${money(p.pnl)}</td><td class="r ${tone(p.pnl_pct)}">${pct(p.pnl_pct)}</td></tr>`).join("") || `<tr><td colspan="8" class="muted">No positions</td></tr>`}${(a.other || []).map(o => `<tr><td>${esc(o.label)} <span class="muted small">(broker value)</span></td><td class="r muted">—</td><td class="r muted">—</td><td class="r muted">—</td><td class="r muted">—</td><td class="r">${money(o.value)}</td><td class="r muted">—</td><td class="r muted">—</td></tr>`).join("")}
    </tbody></table></div></div>`).join("");
  document.querySelectorAll("#raccts td[data-f]").forEach(td => flash(td.dataset.f, +td.dataset.v, td));
  (s.accounts || []).forEach(a => a.positions.forEach(p => heldSyms.add(p.symbol)));
}

/* ------------------------------------------------------------ real-money P&L history */
let pnlRange = "1M", pnlChart = null, pnlSeries = null, barChart = null, barSeries = null;
let pnlBroker = "all";
try { pnlBroker = localStorage.getItem("jv-pnl-broker") || "all"; } catch (e) {}
try { pnlRange = localStorage.getItem("jv-pnl-range") || "1M"; } catch (e) {}
async function loadPnl() {
  document.querySelectorAll("#pnlbroker button").forEach(b => b.classList.toggle("on", b.dataset.b === pnlBroker));
  let d; try { d = await api("/api/real/history?range=" + pnlRange + "&broker=" + pnlBroker + ($("pnlest").checked ? "&estimate=1" : "")); } catch (e) { $("pnlnote").textContent = "P&L history unavailable"; return; }
  document.querySelectorAll("#pnlrange button").forEach(b => b.classList.toggle("on", b.dataset.r === pnlRange));
  const pts = (d.series || []).map(p => ({ time: localTime(p.t), value: p.v }));
  const last = pts.length ? pts[pts.length - 1].value : null;
  $("pnlval").textContent = money(last);
  $("pnlchg").innerHTML = d.change == null ? "" : `<span class="${tone(d.change)}">${arrow(d.change)}${signed(d.change, v => "$" + nf2.format(v))} (${pct(d.change_pct)})</span> <span class="muted small">${pnlRange === "1D" ? "today" : pnlRange === "ALL" ? "all time" : "past " + pnlRange}</span>`;
  if (!pnlChart) { $("pnlchart").innerHTML = ""; pnlChart = Charts.create($("pnlchart")); pnlChart.applyOptions({ timeScale: { timeVisible: pnlRange === "1D" } }); }
  if (pnlSeries) pnlChart.removeSeries(pnlSeries);
  const up = css("--up"), down = css("--down");
  pnlSeries = d.baseline ? pnlChart.addBaselineSeries({ baseValue: { type: "price", price: d.baseline }, lineWidth: 2, priceLineVisible: false,
      topLineColor: up, topFillColor1: up + "55", topFillColor2: up + "08", bottomLineColor: down, bottomFillColor1: down + "08", bottomFillColor2: down + "55" })
    : pnlChart.addAreaSeries({ lineColor: css("--accent"), topColor: css("--accent") + "40", bottomColor: css("--accent") + "05", lineWidth: 2, priceLineVisible: false });
  // Estimated points (before recording began) are marked on the line.
  pnlSeries.setData(pts);
  const firstExact = (d.series || []).find(p => p.exact);
  if (firstExact && (d.series || []).some(p => !p.exact) && pnlRange !== "1D")
    pnlSeries.setMarkers([{ time: localTime(firstExact.t), position: "aboveBar", color: css("--muted"), shape: "arrowDown", text: "recorded from here" }]);
  pnlChart.applyOptions({ timeScale: { timeVisible: pnlRange === "1D" } });
  pnlChart.timeScale().fitContent();
  if (!barChart) { $("pnlbars").innerHTML = ""; barChart = Charts.create($("pnlbars")); barChart.applyOptions({ timeScale: { timeVisible: false } }); barSeries = barChart.addHistogramSeries({ priceLineVisible: false }); }
  barSeries.setData((d.daily_pnl || []).map(p => ({ time: localTime(p.t), value: p.v, color: p.v >= 0 ? up : down })));
  barChart.timeScale().fitContent();
  const u = d.bar_unit || "day";
  $("pnlbarstitle").textContent = u === "hour" ? "Hourly P&L (today)" : "Daily P&L";
  barChart.applyOptions({ timeScale: { timeVisible: u === "hour" } });
  $("pnlstats").innerHTML = (d.daily_pnl || []).length ? `best ${u} <span class="up">${money(d.best_day)}</span> · worst ${u} <span class="down">${money(d.worst_day)}</span> · ${d.up_days} up / ${d.down_days} down ${u}s` : "";
  const notes = [];
  if ((d.series || []).some(p => !p.exact)) notes.push(`Before ${d.estimated_before || "recording began"} the line is an ESTIMATE: today's holdings priced at each past day's close, so earlier trades and deposits are not reflected. Exact values are recorded every 5 minutes from now on.`);
  if (!$("pnlest").checked && d.recording_since) notes.push(`Exact values recorded every 5 minutes since ${d.recording_since}; the chart fills in as history accumulates.`);
  if (pnlRange === "1D" && (d.series || []).length < 3) notes.push("Today's intraday line fills in as the 5-minute recording runs.");
  if ((d.stale || []).length) notes.push("Stale prices: " + d.stale.join(", ") + ".");
  if (d.net_flows) notes.push(`P&L excludes ${money(Math.abs(d.net_flows))} of net ${d.net_flows > 0 ? "deposits" : "withdrawals"} in this range (${(d.flows || []).length} transfer${(d.flows || []).length === 1 ? "" : "s"}); the value line still includes them.`);
  $("pnlnote").textContent = notes.join(" ");
}
$("pnlest").onchange = () => loadPnl();
$("pnlbroker").onclick = e => { const b = e.target.closest("button"); if (!b) return; pnlBroker = b.dataset.b; try { localStorage.setItem("jv-pnl-broker", pnlBroker); } catch (e2) {} loadPnl(); };
$("pnlrange").onclick = e => { const b = e.target.closest("button"); if (!b) return; pnlRange = b.dataset.r; try { localStorage.setItem("jv-pnl-range", pnlRange); } catch (e2) {} loadPnl(); };

/* ------------------------------------------------------------ paper */
let pChart = null, pSeries = [];
let paperSleeve = "apex", cmpChart = null, cmpSeries = {};
try { paperSleeve = localStorage.getItem("jv-paper-sleeve") || "apex"; } catch (e) {}
const SLEEVE_TEXT = {
  apex: ["Scorecard — is APEX working?", "Simulated money in Webull's sandbox. H-ac7f073b6c found this rule did not beat random names historically; read the P&L as a shadow record."],
  ai: ["Scorecard — is the AI & semis basket working?", "Simulated money in a separate Webull sandbox account. A fixed basket (NVDA, AVGO, TSM, AMD, ASML, MSFT, META, GOOGL) chosen in 2026 from today's leaders, so it carries hindsight; it exists to be compared with APEX forward from here."],
};
async function loadCompare() {
  const d = await api("/api/compare");
  $("cmpsince").textContent = d.since ? "since " + new Date(d.since).toLocaleString() : "starts once both books have a snapshot";
  const names = { apex: "APEX", ai: "AI & semis", spy: "SPY" };
  $("cmpret").innerHTML = ["apex", "ai", "spy"].filter(k => d.returns && d.returns[k] != null)
    .map(k => kpi(names[k], `<span class="${tone(d.returns[k])}">${arrow(d.returns[k])}${pct(d.returns[k])}</span>`)).join("");
  if (!cmpChart) { $("cmpchart").innerHTML = ""; cmpChart = Charts.create($("cmpchart")); }
  const colors = { apex: css("--accent"), ai: css("--warn"), spy: css("--muted") };
  for (const k of ["apex", "ai", "spy"]) {
    const pts = ((d.series || {})[k] || []).map(p => ({ time: localTime(Math.floor(new Date(p.ts).getTime() / 1000)), value: p.v }));
    const dedup = pts.filter((p, i) => i === 0 || p.time > pts[i - 1].time);
    if (!cmpSeries[k]) cmpSeries[k] = cmpChart.addLineSeries({ color: colors[k], lineWidth: 2, priceLineVisible: false, lastValueVisible: true });
    cmpSeries[k].setData(dedup);
  }
  cmpChart.timeScale().fitContent();
}
$("psleeve").onclick = e => { const b = e.target.closest("button"); if (!b) return; paperSleeve = b.dataset.s; try { localStorage.setItem("jv-paper-sleeve", paperSleeve); } catch (e2) {} paperView = null; refresh(true); };
let paperView = null;
const DIM_SHORT = { valuation: "Value", quality: "Quality", growth: "Growth", trend: "Trend", options_risk: "Options", crowding: "Crowding" };
async function loadWhy(syms) {
  const d = await api("/api/apex/why?symbols=" + encodeURIComponent(syms));
  $("pwhystatus").textContent = d.status || "";
  $("pwhymeta").textContent = d.as_of ? "inputs as of " + d.as_of : "";
  const dims = Object.keys(DIM_SHORT);
  const rows = Object.entries(d.symbols || {}).sort((a, b) => (b[1].conviction || 0) - (a[1].conviction || 0));
  $("pwhy").innerHTML = `<div class="tablewrap"><table class="t"><thead><tr><th>Symbol</th><th class="r">Conviction</th>${dims.map(k => `<th class="r">${DIM_SHORT[k]}</th>`).join("")}</tr></thead><tbody>${rows.map(([s, x]) => {
    if (!x.scored) return `<tr><td>${esc(s)}</td><td colspan="${dims.length + 1}" class="muted small">${esc(x.why || "unscored")}</td></tr>`;
    const by = Object.fromEntries((x.dimensions || []).map(z => [z.name, z]));
    return `<tr><td>${esc(s)}</td><td class="r mono">${x.conviction == null ? "—" : x.conviction.toFixed(2)}</td>${dims.map(k => { const z = by[k]; return z && z.value != null ? `<td class="r mono" title="${esc(z.evidence || "")}">${z.value.toFixed(2)} <span class="muted small">(+${(z.contribution || 0).toFixed(2)})</span></td>` : `<td class="r muted" title="no data">—</td>`; }).join("")}</tr>`;
  }).join("")}</tbody></table></div>`;
}
function renderPaper() {
  document.querySelectorAll("#psleeve button").forEach(b => b.classList.toggle("on", b.dataset.s === paperSleeve));
  const t = SLEEVE_TEXT[paperSleeve] || SLEEVE_TEXT.apex; $("pcardtitle").textContent = t[0]; $("pnote").textContent = t[1];
  const syms = ((paperView || {}).positions || []).map(p => p.symbol).sort().join(",");
  if (syms && (loadWhy.key !== paperSleeve + syms || Date.now() - (loadWhy.at || 0) > 600000)) {
    loadWhy.key = paperSleeve + syms; loadWhy.at = Date.now(); safe(() => loadWhy(syms));
  }
  const fz = (paperView || {}).feasibility;
  $("pfeascard").hidden = !fz;
  if (fz) {
    $("pfeasmeta").textContent = `${money(fz.nav)} account · ${fz.feasible}/${fz.total} buildable · ${fz.weight_kept == null ? "—" : Math.round(fz.weight_kept * 100) + "%"} of invested weight kept`;
    $("pfeas").innerHTML = `<div class="tablewrap"><table class="t"><thead><tr><th>Symbol</th><th class="r">Paper weight</th><th class="r">Shares at real size</th><th class="r">Real weight</th><th>Why not</th></tr></thead><tbody>${fz.positions.map(p => `<tr><td>${esc(p.symbol)}</td><td class="r">${pct(p.paper_weight)}</td><td class="r ${p.feasible ? "" : "down"}">${p.shares}${p.feasible ? "" : " ✕"}</td><td class="r">${pct(p.real_weight)}</td><td class="muted small">${esc(p.reason || "")}</td></tr>`).join("")}</tbody></table></div>`;
  }
  const s = paperView || {}; if (!s.value && s.value !== 0) return;
  const r = s.start_value ? s.value / s.start_value - 1 : null, sr = s.spy && s.spy_start ? s.spy / s.spy_start - 1 : null;
  $("pkpis").innerHTML = kpi("Account value", money(s.value), asOf(s.ts) + " · broker " + money(s.broker_value)) + kpi("Unrealised P&L", `<span class="${tone(s.unrealized)}">${money(s.unrealized)}</span>`) +
    kpi("Since start", `<span class="${tone(r)}">${pct(r)}</span>`) + kpi("SPY, same period", `<span class="${tone(sr)}">${pct(sr)}</span>`) + kpi("Invested / cash", money(s.invested), "cash " + money(s.cash));
  $("pmeta").textContent = `${s.account || ""} · last rebalance ${s.last_rebalance || "none"}`;
  $("ppos").innerHTML = (s.positions || []).map(p => {
    const span = p.stop && p.target ? Math.max(0, Math.min(1, (p.price - p.stop) / (p.target - p.stop))) : null;
    heldSyms.add(p.symbol);
    return `<tr><td class="sym" data-sym="${esc(p.symbol)}">${esc(p.symbol)}</td><td class="r">${p.qty.toLocaleString()}</td><td class="r">${money(p.cost)}</td><td class="r" data-f="p${esc(p.symbol)}" data-v="${p.price}">${money(p.price)}</td><td class="r ${tone(p.day_pct)}">${arrow(p.day_pct)}${pct(p.day_pct)}</td><td class="r">${money(p.value)}</td><td class="r ${tone(p.pnl)}">${money(p.pnl)}</td><td class="r ${tone(p.r)}">${p.r == null ? "—" : signed(p.r, v => v.toFixed(2)) + "R"}</td>
      <td>${span == null ? "—" : `<div class="bar" title="stop ${money(p.stop)} → target ${money(p.target)}"><i style="left:calc(${(span * 100).toFixed(1)}% - 2px)"></i></div>`}</td></tr>`;
  }).join("") || `<tr><td colspan="9" class="muted">No positions</td></tr>`;
  document.querySelectorAll("#ppos td[data-f]").forEach(td => flash(td.dataset.f, +td.dataset.v, td));
  const c = s.scorecard || {}, b = c.barriers || {}, ci = (a, f) => a ? `95% CI ${f(a[0])} to ${f(a[1])}` : "", rf = v => signed(v, x => x.toFixed(2)) + "R";
  $("pverdict").textContent = c.verdict || ""; $("pverdict").className = "verdict " + (String(c.verdict).startsWith("POSITIVE") ? "good" : String(c.verdict).startsWith("NEGATIVE") ? "bad" : "warn");
  $("pcard").innerHTML = kpi("Closed trades", c.n ?? 0, `stop ${b.stop || 0} · target ${b.target || 0} · time ${b.time || 0} · rotated ${b.rotated || 0}`) +
    kpi("Win rate", c.win_rate == null ? "—" : Math.round(c.win_rate * 100) + "%", ci(c.win_ci, v => Math.round(v * 100) + "%")) +
    kpi("Mean R", c.mean_r == null ? "—" : rf(c.mean_r), ci(c.mean_r_ci, rf) || "interval after 8 trades") + kpi("Mean excess vs SPY", pct(c.mean_excess), `beat SPY ${c.beat_spy ?? 0} of ${c.n ?? 0}`);
  $("porders").innerHTML = (s.orders || []).length ? `<table class="t"><thead><tr><th>Symbol</th><th>Side</th><th class="r">Qty</th><th class="r">Filled</th><th class="r">Limit</th><th>Status</th></tr></thead><tbody>${s.orders.map(o => `<tr><td>${esc(o.symbol)}</td><td>${esc(o.side)}</td><td class="r">${esc(o.total_quantity)}</td><td class="r">${esc(o.filled_quantity)}</td><td class="r">${esc(o.limit_price)}</td><td>${esc(o.status)}</td></tr>`).join("")}</tbody></table>` : `<div class="muted">No open orders</div>`;
  const hist = (s.history || []).filter(h => h.value);
  if (hist.length > 1) {
    if (!pChart) { $("pchart").innerHTML = ""; pChart = Charts.create($("pchart")); pChart.applyOptions({ localization: { priceFormatter: v => v.toFixed(2) } }); }
    pSeries.forEach(x => pChart.removeSeries(x)); pSeries = [];
    const v0 = hist[0].value, s0 = (hist.find(h => h.spy) || {}).spy, seen = new Set();
    const pts = key => hist.filter(h => h[key]).map(h => ({ time: localTime(Math.floor(Date.parse(h.ts) / 1000)), value: 100 * h[key] / (key === "value" ? v0 : s0) })).filter(p => !seen.has(key + p.time) && seen.add(key + p.time));
    [["Paper book", "value", SERIES[0]], ["SPY", "spy", SERIES[1]]].forEach(([title, key, color]) => { const ls = pChart.addLineSeries({ color, lineWidth: 2, title, priceLineVisible: false }); ls.setData(pts(key)); pSeries.push(ls); });
    pChart.timeScale().fitContent();
  }
}

/* ------------------------------------------------------------ screener */
const pctv = v => v == null ? "—" : (v * 100).toFixed(1) + "%";
$("s_run").onclick = async () => {
  const spec = { sort: $("s_sort").value, trend: $("s_trend").value, sector: $("s_sector").value, us_only: $("s_us").checked };
  ["pe_max", "roe_min", "growth_min", "de_max", "vol_max", "price_min", "conv_min"].forEach(k => spec[k] = $("s_" + k).value);
  $("s_run").disabled = true; $("s_status").textContent = " screening…";
  try {
    const r = await (await post("/api/screen", spec)).json(); if (r.error) throw new Error(r.error);
    $("s_sectors").innerHTML = (r.sectors || []).map(x => `<option value="${esc(x)}">`).join("");
    $("s_status").textContent = ` ${r.count} of ${r.universe} match${r.count > 150 ? " (top 150 shown)" : ""}`;
    $("s_rows").innerHTML = r.rows.map(x => `<tr><td class="sym" data-sym="${esc(x.symbol)}">${esc(x.symbol)}</td><td class="muted">${esc(x.sector)}</td><td class="r">${x.conviction == null ? "—" : x.conviction.toFixed(2)}</td><td class="r">${x.pe == null ? "—" : x.pe.toFixed(1)}</td><td class="r">${pctv(x.roe)}</td><td class="r">${pctv(x.margin)}</td><td class="r ${tone(x.growth)}">${pctv(x.growth)}</td><td class="r">${x.debt_equity == null ? "—" : x.debt_equity.toFixed(2)}</td><td class="r ${tone(x.vs_sma200)}">${pctv(x.vs_sma200)}</td><td class="r">${pctv(x.volatility)}</td><td class="r">${money(x.price)}</td></tr>`).join("") || `<tr><td class="muted" colspan="11">No matches</td></tr>`;
  } catch (e) { $("s_status").textContent = " failed: " + e.message; } finally { $("s_run").disabled = false; }
};

/* ------------------------------------------------------------ backtest */
function bform() { const k = $("bkind").value; $("lsym").hidden = k !== "sma200"; $("lsyms").hidden = k !== "compare"; ["letf", "lund", "llev"].forEach(i => $(i).hidden = k !== "leverage"); }
$("bkind").onchange = bform; bform();
let bChart = null;
$("brun").onclick = async () => {
  const spec = { kind: $("bkind").value, start: $("bstart").value, symbol: $("bsym").value, symbols: $("bsyms").value, etf: $("betf").value, underlying: $("bund").value, leverage: $("blev").value };
  $("brun").disabled = true; $("bstatus").textContent = " running…";
  try {
    const r = await (await post("/api/backtest", spec)).json(); if (r.error) throw new Error(r.error);
    const names = Object.keys(r.series);
    $("bout").innerHTML = `<div class="card"><div class="cardhead"><h3>Growth of $1 <span class="chip">EXPLORATORY · run #${r.run_count}</span></h3><div class="small">${names.map((n, i) => `<span style="margin-left:12px"><span style="display:inline-block;width:12px;height:3px;border-radius:2px;background:${SERIES[i % SERIES.length]};vertical-align:middle;margin-right:5px"></span>${esc(n)}</span>`).join("")}</div></div><div class="chart tall" id="bchart"></div></div>
      <div class="card"><div class="tablewrap"><table class="t"><thead><tr><th>Series</th><th class="r">Total</th><th class="r">CAGR</th><th class="r">Volatility</th><th class="r">Sharpe</th><th class="r">Max drawdown</th></tr></thead><tbody>${Object.entries(r.stats).map(([n, s]) => `<tr><td>${esc(n)}</td><td class="r ${tone(s.total)}">${pct(s.total)}</td><td class="r ${tone(s.cagr)}">${pct(s.cagr)}</td><td class="r">${pct(s.vol)}</td><td class="r">${s.sharpe.toFixed(2)}</td><td class="r down">${pct(s.max_dd)}</td></tr>`).join("")}</tbody></table></div>
      <ul class="note">${(r.notes || []).map(n => `<li>${esc(n)}</li>`).join("")}</ul><button class="btn ghost" id="bprereg">✦ Ask JARVIS to draft a pre-registration</button></div>`;
    if (bChart) Charts.remove(bChart);
    bChart = Charts.create($("bchart")); bChart.applyOptions({ timeScale: { timeVisible: false }, localization: { priceFormatter: v => v.toFixed(2) + "×" } });
    names.forEach((n, i) => { const ls = bChart.addLineSeries({ color: SERIES[i % SERIES.length], lineWidth: 2, priceLineVisible: false, title: n }); ls.setData(r.series[n].map(([d, v]) => ({ time: d, value: v }))); });
    bChart.timeScale().fitContent();
    $("bprereg").onclick = () => { openChat(); $("chatin").value = "Draft a pre-registration (do NOT register it) for a proper test of this exploratory result: " + JSON.stringify(r.spec) + ". Stats: " + JSON.stringify(r.stats); };
    $("bstatus").textContent = "";
  } catch (e) { $("bstatus").textContent = " failed: " + e.message; } finally { $("brun").disabled = false; }
};

/* ------------------------------------------------------------ research & controls */
async function loadResearch() {
  const r = await api("/api/research"), c = r.status_counts || {};
  const rv = r.review || {};
  $("rrevwhen").textContent = rv.generated ? "generated " + new Date(rv.generated).toLocaleString() + (rv.paused && rv.paused.length ? " · PAUSED: " + rv.paused.join(", ") : "") : "";
  $("rrev").innerHTML = rv.markdown ? md(rv.markdown) : `<div class="muted">No review yet; the first runs Friday after the close.</div>`;
  $("rsk").innerHTML = kpi("Registered trials", r.hypotheses.length) + kpi("Rejected", c.TESTED_REJECTED || 0, "", "down") + kpi("Supported", c.TESTED_SUPPORTED || 0, "", "up") + kpi("Awaiting test", c.PRE_REGISTERED || 0) + kpi("Exploratory backtests", r.exploratory_runs);
  const cl = st => st === "TESTED_REJECTED" ? "down" : st === "TESTED_SUPPORTED" ? "up" : "muted";
  $("rhyp").innerHTML = r.hypotheses.map((h, i) => `<tr style="cursor:pointer" data-i="${i}"><td class="mono small">${esc(h.registered)}</td><td class="mono small">${esc(h.id)}</td><td class="${cl(h.status)}">${esc((h.status || "").replace("TESTED_", ""))}</td><td class="muted">${esc(h.family)}</td><td class="wrap">${esc(h.statement)}</td></tr><tr hidden id="rc${i}"><td colspan="5" class="wrap small" style="color:var(--ink-2)">${esc(h.conclusion || "No conclusion recorded yet.")}</td></tr>`).join("");
  document.querySelectorAll("#rhyp tr[data-i]").forEach(tr => tr.onclick = () => { const x = $("rc" + tr.dataset.i); x.hidden = !x.hidden; });
  $("rled").innerHTML = r.ledger.map(e => `<tr><td class="mono small">${esc(e.time)}</td><td class="muted">${esc(e.type)}</td><td>${esc(e.verdict)}</td><td class="wrap">${esc(e.hypothesis)}</td></tr>`).join("");
}
/* ------------------------------------------------------------ map */
/* Every wing of JARVIS from jarvis_map.yaml. Status is always written out, never
   shown by colour alone. "Work on this" and "Create" open the chat with a prompt
   scoped to one wing, so new work extends what exists. */
let mapData = null, mapFilter = "all", mapSel = null;
const MAP_STATUS = { active: "in use", gated: "gated", dormant: "dormant", retired: "retired" };
const MAP_VERDICT = { tool: "tool", adopted: "adopted", partly_supported: "partly supported", in_test: "in test",
  tested_failed: "tested: failed", measured: "measured", untested: "untested" };
const MAP_SIDE = ["research", "platform"];
async function loadMap() { mapData = await api("/api/map"); renderMap(); }
function mapAttention(w) { return w.open.length > 0 || w.stale || w.status === "dormant"; }
function mapVisible(w) {
  const q = ($("mapq").value || "").trim().toLowerCase();
  if (q && !(w.name + " " + w.id + " " + w.summary + " " + w.files.join(" ")).toLowerCase().includes(q)) return false;
  if (mapFilter === "live") return w.status === "active" || w.status === "gated";
  if (mapFilter === "attention") return mapAttention(w);
  if (mapFilter === "retired") return w.status === "retired";
  return true;
}
function wingCard(w) {
  const flags = (w.open.length ? `<span class="wflag" title="${esc(w.open.join("\n"))}">● ${w.open.length} open</span>` : "") +
    (w.stale ? `<span class="wflag" title="In use but untouched for over 30 days">◷ stale</span>` : "");
  return `<button type="button" class="wing s-${esc(w.status)}${mapSel === w.id ? " sel" : ""}" data-w="${esc(w.id)}">
    <span class="wname">${esc(w.name)}</span>
    <span class="wtags"><span class="wst">${esc(MAP_STATUS[w.status] || w.status)}</span><span class="wv v-${esc(w.verdict)}">${esc(MAP_VERDICT[w.verdict] || w.verdict)}</span></span>
    <span class="wmeta">${w.n_files} files · ${w.tests} tests · ${esc(w.last_touched || "—")}</span>${flags ? `<span class="wflags">${flags}</span>` : ""}</button>`;
}
function renderMap() {
  const m = mapData; if (!m) return;
  const W = m.wings, cnt = f => W.filter(f).length, open = W.reduce((a, w) => a + w.open.length, 0);
  $("mapkpis").innerHTML = kpi("Wings", W.length, `${cnt(w => w.status === "active")} in use · ${cnt(w => w.status === "gated")} gated`) +
    kpi("Dormant or retired", cnt(w => w.status === "dormant" || w.status === "retired"), "kept as history, not deleted") +
    kpi("Open items", open, `across ${cnt(w => w.open.length)} wings`, open ? "" : "up") +
    kpi("Signals adopted", cnt(w => w.verdict === "adopted"), `${cnt(w => w.verdict === "tested_failed")} tested and failed · ${cnt(w => w.verdict === "in_test")} in test`) +
    kpi("Files outside any wing", m.unmapped.length, m.unmapped.length ? "add them to a wing" : "every module has a home", m.unmapped.length ? "down" : "up");
  $("mapissues").innerHTML = m.errors.length ? `<div class="verdict bad small"><b>The map is out of step with the code.</b> ${m.errors.slice(0, 6).map(esc).join(" · ")}${m.errors.length > 6 ? ` · and ${m.errors.length - 6} more` : ""}</div>` : "";
  $("mapmeta").textContent = `checked ${m.generated} · map edited ${m.updated}`;
  const stages = m.stages, col = s => {
    const ws = W.filter(w => w.stage === s.id && mapVisible(w));
    return `<div class="stage"><div class="sname">${esc(s.name)}</div><div class="sq">${esc(s.question)}</div>${ws.map(wingCard).join("") || `<div class="muted small sempty">nothing in this filter</div>`}</div>`;
  };
  $("mappipe").innerHTML = stages.filter(s => !MAP_SIDE.includes(s.id)).map(col).join("");
  $("mapside").innerHTML = `<div class="sidegrid">${stages.filter(s => MAP_SIDE.includes(s.id)).map(col).join("")}</div>`;
  $("maplegend").innerHTML = Object.entries(MAP_STATUS).map(([k, v]) => `<span class="lgw s-${k}"><i></i>${v}</span>`).join("") +
    `<span class="muted">· ● open items · ◷ in use but untouched 30+ days</span>`;
  document.querySelectorAll("#v-map .wing").forEach(b => b.onclick = () => mapShow(b.dataset.w));
  if (mapSel) mapShow(mapSel, false);
  const sel = $("mapwing"); if (!sel.options.length) {
    sel.innerHTML = stages.map(s => `<optgroup label="${esc(s.name)}">${W.filter(w => w.stage === s.id && w.status !== "retired").map(w => `<option value="${esc(w.id)}">${esc(w.name)}</option>`).join("")}</optgroup>`).join("") +
      `<option value="__new">A new wing (needs a reason)</option>`;
  }
}
function mapShow(id, scroll = true) {
  const w = mapData.wings.find(x => x.id === id); if (!w) return;
  mapSel = id; document.querySelectorAll("#v-map .wing").forEach(b => b.classList.toggle("sel", b.dataset.w === id));
  const stage = (mapData.stages.find(s => s.id === w.stage) || {}).name || w.stage, el = $("mapdetail");
  el.innerHTML = `<div class="cardhead"><div><h3>${esc(stage)}</h3><div class="dname">${esc(w.name)}</div></div><button class="iconbtn" id="mapclose" aria-label="Close">✕</button></div>
    <div class="wtags big"><span class="wst s-${esc(w.status)}">${esc(MAP_STATUS[w.status] || w.status)}</span><span class="wv v-${esc(w.verdict)}">verdict: ${esc(MAP_VERDICT[w.verdict] || w.verdict)}</span><span class="muted small">${w.n_files} files · ${w.tests} test files · last changed ${esc(w.last_touched || "—")}${w.stale ? " · stale" : ""}</span></div>
    <p class="dsum">${esc(w.summary)}</p>
    ${w.run ? `<div class="dk">How to run</div><div class="mono small drun">${esc(w.run)}</div>` : ""}
    ${w.open.length ? `<div class="dk">Open items</div><ul class="dopen">${w.open.map(o => `<li>${esc(o)}</li>`).join("")}</ul>` : ""}
    ${w.docs.length ? `<div class="dk">Docs</div><div class="mono small">${w.docs.map(esc).join(" · ")}</div>` : ""}
    <details class="dfiles"><summary>${w.n_files} files</summary><div class="mono small">${w.files.map(esc).join("<br>")}</div></details>
    <div class="btnrow" style="margin-top:12px"><button class="btn" id="mapwork">✦ Work on this</button><button class="btn ghost" id="mapstatus">Where does it stand?</button></div>`;
  el.hidden = false;
  $("mapclose").onclick = () => { el.hidden = true; mapSel = null; document.querySelectorAll("#v-map .wing.sel").forEach(b => b.classList.remove("sel")); };
  $("mapwork").onclick = () => mapChat(`Work on the JARVIS wing "${w.name}" (id ${w.id}, stage ${stage}). Read its entry in jarvis_map.yaml and its main files first (${w.files.slice(0, 10).join(", ")}${w.files.length > 10 ? ", …" : ""}). Extend this wing rather than starting something new: any new module goes into this wing's files in jarvis_map.yaml, and scripts/build_jarvis_map.py --check must pass.${w.open.length ? " Its open items: " + w.open.join(" | ") : ""}\n\nWhat I want to do: `);
  $("mapstatus").onclick = () => mapChat(`Give me a short status report on the JARVIS wing "${w.name}" (id ${w.id}): what it does today, whether the current workflow uses it, its research verdict, and what is open. Read jarvis_map.yaml and the code; change nothing.`);
  if (scroll) el.scrollIntoView({ behavior: "smooth", block: "start" });
}
function mapChat(prompt) { newChat(); const t = $("chatin"); t.value = prompt; t.focus(); t.setSelectionRange(t.value.length, t.value.length); }
$("mapfilter").querySelectorAll("button").forEach(b => b.onclick = () => { mapFilter = b.dataset.f; $("mapfilter").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); renderMap(); });
$("mapq").oninput = () => renderMap();
$("mapcreate").onclick = () => { $("mapnew").hidden = false; $("mapidea").focus(); };
$("mapnewclose").onclick = () => { $("mapnew").hidden = true; };
$("mapwing").onchange = () => { $("mapwhyl").hidden = $("mapwing").value !== "__new"; };
$("mapplan").onclick = () => {
  const idea = $("mapidea").value.trim(), wid = $("mapwing").value, why = $("mapwhy").value.trim();
  if (!idea) { $("mapnewmsg").textContent = "Describe what you want first."; return; }
  if (wid === "__new" && !why) { $("mapnewmsg").textContent = "Say why no existing wing fits."; return; }
  $("mapnewmsg").textContent = "";
  const w = mapData && mapData.wings.find(x => x.id === wid);
  const where = w ? `It extends the existing wing "${w.name}" (id ${w.id}); read that wing's entry in jarvis_map.yaml and its files first.`
    : `I think it needs a NEW wing, because: ${why}. Before building, check jarvis_map.yaml for an existing wing that fits and tell me if one does. Only if none fits, add a new wing with a why_new line.`;
  mapChat(`I want to add to JARVIS: ${idea}\n\n${where} Propose a short plan first (which files change, any new file and which wing it joins, how it is tested) and wait for my go-ahead. Keep jarvis_map.yaml in step so scripts/build_jarvis_map.py --check passes.`);
};
let jobId = null, jobTimer = null;
async function loadControls() {
  const c = await api("/api/controls");
  if (!$("cbtns").innerHTML) $("cbtns").innerHTML = Object.entries(c.actions).map(([k, v]) => `<button class="btn${k.startsWith("pause") ? " danger" : k.startsWith("resume") || k === "paper_preview" || k === "snapshot" ? " ghost" : ""}" data-a="${k}">${esc(v)}</button>`).join("");
  document.querySelectorAll("#cbtns button").forEach(b => b.onclick = () => runAction(b.dataset.a, b.textContent));
  $("ctasks").innerHTML = (c.tasks || []).map(t => `<tr><td>${esc(t.name)}</td><td class="${t.state === "Ready" || t.state === "Running" ? "up" : "down"}">● ${esc(t.state)}</td><td class="mono small">${esc(t.last || "")}</td><td class="mono small">${esc(t.next || "")}</td><td class="r mono">${esc(t.result)}</td></tr>`).join("");
}
async function runAction(name, label) {
  if (name.includes("rebalance") && !confirm("Force a full paper rebalance now? This sends PAPER orders to the sandbox account.")) return;
  try { const r = await (await post("/api/action", { name })).json(); if (r.error) throw new Error(r.error); jobId = r.id; $("cjobname").textContent = label; $("cjob").textContent = "starting…"; clearInterval(jobTimer); jobTimer = setInterval(pollJob, 1500); }
  catch (e) { $("cjob").textContent = "Could not start: " + e.message; }
}
async function pollJob() {
  if (!jobId) return;
  try { const j = await api("/api/job/" + jobId); $("cjob").textContent = (j.lines || []).join("\n") + (j.running ? "\n… running" : "\n\n— finished, exit code " + j.code); $("cjob").scrollTop = 1e9; if (!j.running) { clearInterval(jobTimer); loadControls(); } } catch (e) {}
}

/* ------------------------------------------------------------ symbol view */
let symChart = null;
async function loadSymbol() {
  const sym = symbol; if (!sym) return;
  $("symhead").innerHTML = `<div class="skeleton" style="height:44px;width:320px"></div>`;
  $("symrange").innerHTML = ["1D", "5D", "1M", "6M", "1Y", "5Y"].map(r => `<button data-r="${r}" class="${r === "1D" ? "on" : ""}">${r}</button>`).join("");
  if (symChart && symChart.chart) Charts.remove(symChart.chart);
  $("symchart").innerHTML = "";
  symChart = new PriceChart($("symchart"), sym, "1D", (last, base) => {
    const el = $("sympx"); if (!el) return; const c = last != null && base ? last / base - 1 : null;
    el.innerHTML = `${money(last)}<div class="small ${tone(c)}">${arrow(c)}${last != null && base ? signed(last - base, v => nf2.format(v)) : ""} (${pct(c)}) <span class="muted">${symChart.rng === "1D" ? "today" : symChart.rng}</span></div>`;
  });
  $("symrange").onclick = e => { const b = e.target.closest("button"); if (!b) return; $("symrange").querySelectorAll("button").forEach(x => x.classList.toggle("on", x === b)); symChart.load(b.dataset.r); };
  let d; try { d = await api("/api/symbol?symbol=" + encodeURIComponent(sym)); } catch (e) { $("symhead").innerHTML = `<div class="err">Could not load ${esc(sym)}</div>`; return; }
  if (symbol !== sym) return;
  const p = d.profile || {}, f = d.fundamentals;
  $("symhead").innerHTML = `${p.logo ? `<img src="${esc(p.logo)}" alt="">` : ""}<div><div class="t1">${esc(sym)} <span class="muted" style="font-weight:500;font-size:16px">${esc(p.name || "")}</span></div>
    <div class="t2">${[p.finnhubIndustry, p.exchange, p.marketCapitalization ? "mkt cap $" + (p.marketCapitalization / 1000).toFixed(1) + "B" : ""].filter(Boolean).map(esc).join(" · ")}</div></div>
    <div class="price mono" id="sympx"></div><button class="btn ghost small" id="symask">✦ Ask JARVIS about ${esc(sym)}</button>`;
  $("symask").onclick = () => { openChat(); $("chatin").value = `Give me a concise analysis of ${sym}: what it does, recent news, trend, valuation vs peers, and the main risks. Use JARVIS's data where it has it.`; };
  await symChart.load("1D");
  $("symfund").innerHTML = f ? kpi("APEX conviction", f.conviction == null ? "—" : num(f.conviction, 3), "ranking of evidence, not a forecast") + kpi("P/E", f.pe == null ? "—" : num(f.pe, 1)) + kpi("ROE", pctv(f.roe)) + kpi("Operating margin", pctv(f.margin)) + kpi("Revenue growth", `<span class="${tone(f.growth)}">${pctv(f.growth)}</span>`) + kpi("Debt / equity", f.debt_equity == null ? "—" : num(f.debt_equity)) + kpi("vs 200-day avg", `<span class="${tone(f.vs_sma200)}">${pctv(f.vs_sma200)}</span>`) + kpi("Volatility (1y)", pctv(f.volatility))
    : `<div class="card muted">${esc(sym)} is outside JARVIS's fundamentals universe (ETFs, funds and new listings usually are). Chart and news still work.</div>`;
  $("symnews").innerHTML = (d.news || []).map(newsItem).join("") || `<div class="muted">No recent headlines.</div>`;
}

/* ------------------------------------------------------------ chat + history */
let sid = null; try { sid = localStorage.getItem("jv-chat-sid"); } catch (e) {}
function md(t) {
  let h = esc(t);
  h = h.replace(/```(\w*)\n([\s\S]*?)```/g, (m, l, c) => `<pre><code>${c}</code></pre>`);
  h = h.replace(/^#{1,4} (.+)$/gm, "<strong>$1</strong>");
  h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return h.replace(/\n/g, "<br>").replace(/<pre><code>([\s\S]*?)<\/code><\/pre>/g, (m, c) => "<pre><code>" + c.replace(/<br>/g, "\n") + "</code></pre>");
}
function addMsg(cls, html) { const d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html; $("chatlog").appendChild(d); $("chatlog").scrollTop = 1e9; return d; }
const SUGGEST = ["What moved the market today?", "How are my real positions doing?", "Explain today's macro picture", "Add a new card to the Overview page", "Backtest QQQ with a 200-day filter since 2010"];
function welcome() {
  $("chatlog").innerHTML = ""; $("chattitle").textContent = "✦ Ask JARVIS";
  const d = addMsg("ai", `Ask anything, or ask me to <strong>build or change this app</strong>. I can read JARVIS's data, run analyses and backtests, search the web, and edit the code. I cannot place or cancel real-money orders.<div class="suggest">${SUGGEST.map(s => `<button type="button">${esc(s)}</button>`).join("")}</div>`);
  d.querySelectorAll(".suggest button").forEach(b => b.onclick = () => { $("chatin").value = b.textContent; $("chatin").focus(); });
}
function setSid(id) { sid = id; try { id ? localStorage.setItem("jv-chat-sid", id) : localStorage.removeItem("jv-chat-sid"); } catch (e) {} }
async function loadChat(id, open = true) {
  try {
    const c = await api("/api/chats/" + encodeURIComponent(id));
    $("chatlog").innerHTML = ""; $("chattitle").textContent = "✦ " + (c.title || "Chat").slice(0, 40);
    (c.messages || []).forEach(m => m.role === "user" ? addMsg("me", esc(m.text)) : addMsg("ai", (m.tools && m.tools.length ? `<div class="tool">⚙ ${esc(m.tools.slice(-6).map(t => t.replace(/^mcp__[^_]+__/, "")).join(" · "))}</div>` : "") + md(m.text || "")));
    setSid(id); $("chathist").hidden = true; if (open) openChat();
  } catch (e) { if (open) toast("Could not open that chat"); else welcome(); }
}
function openChat() { $("chat").hidden = false; setTimeout(() => $("chatin").focus(), 50); }
function newChat() { setSid(null); welcome(); $("chathist").hidden = true; openChat(); }
$("chatbtn").onclick = openChat; $("chatclose").onclick = () => $("chat").hidden = true;
$("chatnew").onclick = newChat; $("chatsnew").onclick = newChat;
$("chatwide").onclick = () => $("chat").classList.toggle("wide");
const when = t => t ? new Date(t).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
async function renderHistory(q = "") {
  try {
    const list = (await api("/api/chats?q=" + encodeURIComponent(q))).chats || [];
    $("chathistlist").innerHTML = list.map(c => `<div class="hitem" data-id="${esc(c.id)}"><div class="t">${esc(c.title)}</div><div class="m">${when(c.updated)} · ${c.turns} message${c.turns === 1 ? "" : "s"}</div></div>`).join("") || `<div class="muted small">No saved chats yet.</div>`;
    $("chathistlist").querySelectorAll(".hitem").forEach(el => el.onclick = () => loadChat(el.dataset.id));
  } catch (e) {}
}
$("chathistbtn").onclick = () => { const h = $("chathist"); h.hidden = !h.hidden; if (!h.hidden) { renderHistory($("chathistq").value); $("chathistq").focus(); } };
$("chathistq").oninput = e => renderHistory(e.target.value);
async function renderChatsView() {
  const q = $("chatsearch").value;
  const list = (await api("/api/chats?q=" + encodeURIComponent(q))).chats || [];
  $("chatlist").innerHTML = list.map(c => `<div class="ccard" data-id="${esc(c.id)}"><div class="t">${esc(c.title)}</div><div class="p">${esc(c.preview || "")}</div>
    <div class="m"><span>${when(c.updated)} · ${c.turns} message${c.turns === 1 ? "" : "s"}</span><button class="btn ghost small" data-del="${esc(c.id)}">Delete</button></div></div>`).join("") || `<div class="card muted">No saved chats yet. Start one with ✦ New chat.</div>`;
  $("chatlist").querySelectorAll(".ccard").forEach(el => el.onclick = e => { if (e.target.dataset.del) return; loadChat(el.dataset.id); });
  $("chatlist").querySelectorAll("[data-del]").forEach(b => b.onclick = async e => { e.stopPropagation(); if (!confirm("Delete this chat from your history?")) return; await post("/api/chats/delete", { id: b.dataset.del }); if (sid === b.dataset.del) newChat(); renderChatsView(); });
}
$("chatsearch").oninput = () => renderChatsView();
$("chatin").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); $("chatform").requestSubmit(); } });
$("chatform").onsubmit = async e => {
  e.preventDefault(); const text = $("chatin").value.trim(); if (!text) return; $("chatin").value = "";
  if ($("chatlog").querySelector(".suggest")) $("chatlog").innerHTML = "";
  if (!sid) $("chattitle").textContent = "✦ " + text.slice(0, 40);
  addMsg("me", esc(text)); const out = addMsg("ai", "<span class='tool'>thinking…</span>"); let buf = "", tools = []; $("chatsend").disabled = true;
  try {
    const res = await post("/api/chat", { message: text, session_id: sid }); const rd = res.body.getReader(), dec = new TextDecoder(); let pend = "";
    while (true) {
      const { value, done } = await rd.read(); if (done) break; pend += dec.decode(value, { stream: true }); let i;
      while ((i = pend.indexOf("\n\n")) >= 0) {
        const line = pend.slice(0, i).replace(/^data: /, ""); pend = pend.slice(i + 2); if (!line) continue; const ev = JSON.parse(line);
        if (ev.type === "text") buf += ev.text; else if (ev.type === "tool") tools.push(ev.name.replace(/^mcp__[^_]+__/, ""));
        else if ((ev.type === "session" || ev.type === "done") && ev.session_id) setSid(ev.session_id);
        else if (ev.type === "error") buf += "\n\n**" + ev.text + "**";
        out.innerHTML = (tools.length ? `<div class="tool">⚙ ${esc(tools.slice(-6).join(" · "))}${tools.length > 6 ? " +" + (tools.length - 6) : ""}</div>` : "") + (buf ? md(buf.trim()) : "<span class='tool'>working…</span>"); $("chatlog").scrollTop = 1e9;
      }
    }
  } catch (err) { out.innerHTML += `<div class="err">${esc(err.message)} — the reply keeps running on the PC and will be in your history.</div>`; } finally { $("chatsend").disabled = false; }
};

/* ------------------------------------------------------------ refresh loop */
const last = {};
const due = (k, ms, force) => { if (force || !last[k] || Date.now() - last[k] > ms) { last[k] = Date.now(); return true; } return false; };
async function safe(fn) { try { await fn(); setLive(true); } catch (e) { console.warn(e); } }
/* System health: shown only when a scheduled job is overdue or failing. A
   healthy web server does not mean healthy trading, so this reads the jobs'
   own heartbeats (data/paper/heartbeats), not the server's. */
const JOB_NAMES = { paper_trade: "APEX trading", paper_trade_ai: "AI-basket trading", paper_snapshot: "5-min snapshot", real_recorder: "real-money recorder", paper_review: "weekly review" };
async function loadHealth() {
  const d = await api("/api/health"), bad = (d.jobs || []).filter(j => j.overdue || j.failing);
  const exc = d.exceptions || [], warn = exc.filter(e => e.level === "warn"), info = exc.filter(e => e.level !== "warn");
  const el = $("healthbar");
  if (!bad.length && !exc.length) { el.hidden = true; return; }
  el.hidden = false;
  el.className = "verdict " + (bad.length || warn.length ? "warn" : "");
  const items = [
    ...bad.map(j => `${esc(JOB_NAMES[j.job] || j.job)} ${j.failing ? "failed" : "overdue"}${j.age_min != null ? ` (last ${Math.round(j.age_min)} min ago)` : " (never ran)"}${j.note ? ": " + esc(j.note) : ""}`),
    ...warn.map(e => esc(e.text)),
    ...info.map(e => `<span class="muted">${esc(e.text)}</span>`),
  ];
  el.innerHTML = `<b>${bad.length || warn.length ? "Needs attention" : "For your info"}:</b><ul style="margin:4px 0 0 18px;padding:0">${items.map(t => `<li>${t}</li>`).join("")}</ul>`;
}

async function loadTax() {
  const d = await api("/api/tax"); if (!d || !d.positions) return;
  $("taxcard").hidden = false;
  const losses = d.positions.filter(p => p.status !== "no loss" && p.status !== "tax-sheltered");
  $("taxmeta").textContent = `${losses.length} position(s) at a loss · covered: ${(d.coverage.covered || []).length} Robinhood account(s)`;
  const cls = { "window open": "down", "cannot confirm": "", "clear today": "up" };
  $("tax").innerHTML = losses.length ? `<div class="tablewrap"><table class="t"><thead><tr><th>Symbol</th><th>Account</th><th class="r">Unrealised</th><th>Status</th><th>Detail</th></tr></thead><tbody>${losses.map(p => `<tr><td>${esc(p.symbol)}</td><td class="small">${esc(p.account)}</td><td class="r down">${money(p.unrealized)}</td><td class="${cls[p.status] || ""}">${esc(p.status)}</td><td class="small muted">${esc(p.detail)}</td></tr>`).join("")}</tbody></table></div>` : `<div class="muted">No position is at a loss, so there is nothing to check.</div>`;
  const recent = (d.recent_sales || []).map(s => `${esc(s.symbol)} sold ${esc(s.sold)} with buys ${esc(s.buys.join(", "))}`);
  $("taxnote").textContent = (recent.length ? "Recent sales near a repurchase: " + recent.join("; ") + ". " : "") + d.note + " Uncovered: " + d.coverage.uncovered.join("; ") + ".";
}

async function loadSma() {
  const d = await api("/api/sma200"), el = $("smaline"); if (!d || !d.date) return;
  el.hidden = false;
  el.innerHTML = `<b>Market filter (SPY vs 200-day average, decided monthly):</b> ${d.held_now === "OUT" ? "<span class='down'>OUT: the rule holds cash</span>" : "<span class='up'>IN: the rule holds stocks</span>"} · SPY is ${pct(Math.abs(d.gap_pct))} ${d.gap_pct >= 0 ? "above" : "below"} its 200-day average (${esc(d.date)}) · last decision ${esc(d.last_decision_date || "?")}, next at the month-end close. <span class="muted">The one supported result (H-a63045821c): historically it cut the worst drawdown about in half and gave up ~0.4-0.9%/yr of return. Advisory only; tracked forward, not traded.</span>`;
}

async function refresh(force) {
  const open = tickClock(), live = open ? 5000 : 60000;
  if (due("health", 60000, force)) safe(loadHealth);
  if (view === "overview") {
    if (!ovCharts.SPY) buildOverview();
    if (open && due("ovq", live, force)) safe(async () => { const q = (await api("/api/quotes?symbols=SPY,QQQ,IWM")).quotes; OV.forEach(o => q[o.s] && ovCharts[o.s].rng === "1D" && ovCharts[o.s].live(q[o.s].price)); });
    if (due("sectors", 30000, force)) safe(async () => { sectorData = await api("/api/sectors"); renderHeat(); });
    if (due("market", 300000, force && !marketData)) safe(async () => { marketData = await api("/api/market"); renderMovers(); });
    if (due("macro", 3600000, force && !macroData)) safe(async () => { macroData = await api("/api/macro"); renderOvKpis(); });
    if (due("mnews", 300000, force && !mnews)) safe(async () => { mnews = await api("/api/news/market"); renderOvKpis(); $("ovnews").innerHTML = (mnews.items || []).slice(0, 8).map(newsItem).join(""); });
    if (due("realk", 15000, force)) safe(async () => { realData = await api("/api/real"); renderOvKpis(); });
    if (due("paperk", 15000, force)) safe(async () => { paperData = await api("/api/state"); renderOvKpis(); });
  } else if (view === "markets") {
    if (due("market", 300000, force)) safe(async () => { marketData = await api("/api/market"); renderMarkets(); });
    if (due("macro", 3600000, force && !macroData)) safe(async () => { macroData = await api("/api/macro"); renderMacro(); renderMarkets(); });
    renderMacro(); renderMarkets();
  } else if (view === "news") {
    renderNews();
    if (newsMode === "market" && due("mnews", 300000, force && !mnews)) safe(async () => { mnews = await api("/api/news/market"); renderNews(); });
    if (newsMode === "holdings" && due("hnews", 900000, force && !hnews)) safe(async () => { hnews = await api("/api/news"); renderNews(); });
  } else if (view === "real") { if (due("sma", 600000, force)) safe(loadSma); if (due("tax", 1800000, force)) safe(loadTax); if (due("real", 10000, force)) safe(async () => { realData = await api("/api/real"); renderReal(); }); if (due("pnl", 60000, force)) safe(loadPnl); }
  else if (view === "paper") {
    if (due("paper", 5000, force)) safe(async () => { paperView = await api("/api/state?sleeve=" + paperSleeve); renderPaper(); });
    if (due("cmp", 60000, force)) safe(loadCompare);
  }
  else if (view === "research") { if (due("research", 60000, force)) safe(loadResearch); }
  else if (view === "map") { if (due("map", 300000, force && !mapData)) safe(loadMap); }
  else if (view === "controls") { if (due("controls", 15000, force)) safe(loadControls); }
  else if (view === "chats") { if (force) safe(renderChatsView); }
  else if (view === "symbol") {
    if (force) safe(loadSymbol);
    else if (open && symChart && symChart.rng === "1D" && due("symq", live)) safe(async () => { const q = (await api("/api/quotes?symbols=" + symbol)).quotes[symbol]; if (q) symChart.live(q.price); });
  }
  if (due("tape", live, force && !lastQuotes.SPY)) tickTape();
}

/* ------------------------------------------------------------ boot */
(async function boot() {
  await loadTape();
  const h = location.hash.slice(1);
  if (h.startsWith("symbol/")) go("symbol", h.split("/")[1]);
  else { let v = h; if (!VIEWS.includes(v)) { try { v = localStorage.getItem("jv-view") || "overview"; } catch (e) { v = "overview"; } } go(v); }
  // Holdings feed the tape: load both books once in the background.
  safe(async () => { realData = await api("/api/real"); (realData.accounts || []).forEach(a => a.positions.forEach(p => heldSyms.add(p.symbol))); });
  safe(async () => { paperData = await api("/api/state"); (paperData.positions || []).forEach(p => heldSyms.add(p.symbol)); });
  if (sid) loadChat(sid, false); else welcome();
  setInterval(() => refresh(false), 5000);
})();
