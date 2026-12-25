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
    if (typeof renderReal === "function" && realData) renderReal();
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
  return mix(css("--neutral-cell"), t >= 0 ? css("--up") : css("--down"), 0.12 + 0.6 * a);  // calmer: strong colour only for big moves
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
    kpi("VIX", m.VIXCLS ? num(m.VIXCLS.value) : "—", m.VIXCLS ? `${signed(m.VIXCLS.chg_1m || 0, v => v.toFixed(2))} vs 1m` : "") +
    kpi("10-year yield", m.DGS10 ? num(m.DGS10.value) + "%" : "—", m.T10Y2Y ? `curve ${num(m.T10Y2Y.value)}pp` : "") +
    kpi("News sentiment", ms && ms.score != null ? (ms.score > 0.15 ? "Bullish" : ms.score < -0.15 ? "Bearish" : "Neutral") : "—", ms && ms.score != null ? `score ${num(ms.score)} · ${ms.articles} macro articles` : "", ms && ms.score > 0.15 ? "up" : ms && ms.score < -0.15 ? "down" : "");
}
/* Overview: the two books first, side by side. Each card is a summary; clicking
   it opens the full page with every detail. */
let realHist = null;
function areaSpark(vals, tone_) {
  if (!vals || vals.length < 2) return `<div class="spark-empty">not enough history yet</div>`;
  const lo = Math.min(...vals), hi = Math.max(...vals), W = 400, H = 64, r = hi - lo || 1;
  const xy = vals.map((v, i) => [(i / (vals.length - 1) * W), (H - 4 - (v - lo) / r * (H - 10))]);
  const line = xy.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  const c = tone_ === "down" ? css("--down") : tone_ === "up" ? css("--up") : css("--muted");
  const id = "g" + Math.random().toString(36).slice(2, 8);
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="trend"><defs><linearGradient id="${id}" x1="0" x2="0" y1="0" y2="1"><stop offset="0" stop-color="${c}" stop-opacity=".22"/><stop offset="1" stop-color="${c}" stop-opacity="0"/></linearGradient></defs>
    <path d="${line} L${W} ${H} L0 ${H} Z" fill="url(#${id})"/><path d="${line}" fill="none" stroke="${c}" stroke-width="1.6" vector-effect="non-scaling-stroke" stroke-linejoin="round"/></svg>`;
}
function liveAge(ts) { if (!ts) return null; return Math.max(0, Math.round((Date.now() - new Date(ts).getTime()) / 1000)); }
function ageTxt(s) { return s == null ? "" : s < 60 ? s + "s ago" : s < 3600 ? Math.round(s / 60) + " min ago" : Math.round(s / 3600) + " h ago"; }
function renderBooks() {
  const h = new Date().getHours();
  $("ovhello").textContent = h < 5 ? "Good evening" : h < 12 ? "Good morning" : h < 18 ? "Good afternoon" : "Good evening";
  // Real money
  const s = realData || {}, accts = s.accounts || [];
  const base = s.total != null && s.day != null ? s.total - s.day : null, age = liveAge(s.ts);
  const { parts, tot, ranked } = realAlloc(s);
  const hist = realHist && realHist.series ? realHist.series.map(p => p.v) : null;
  const top = [];
  accts.forEach(a => a.positions.forEach(p => top.push(p)));
  const merged = {}; top.forEach(p => { const m = merged[p.symbol] || (merged[p.symbol] = { symbol: p.symbol, value: 0, day: 0, dayKnown: false }); m.value += p.value || 0; if (p.day_pct != null && p.value) { m.day += p.value - p.value / (1 + p.day_pct); m.dayKnown = true; } });
  const rows = Object.values(merged).sort((a, b) => b.value - a.value).slice(0, 4);
  $("ovreal").innerHTML = `<div class="bk-top"><span class="bk-label">Real money</span>
      <span class="livetag${age == null || age > 30 || s.error ? " stale" : ""}"><i></i>${s.ts ? (age > 30 ? "updated " : "Live · ") + ageTxt(age) : s.error ? "Robinhood unreachable" : "connecting…"}</span><span class="bk-open">Open →</span></div>
    <div class="bk-total">${bigMoney(s.total)}</div>
    <div class="bk-sub">${s.day != null ? `<b class="${tone(s.day)}">${arrow(s.day)}${signed(s.day, v => "$" + nf2.format(v))}${base ? ` (${pct(s.day / base)})` : ""}</b> today` : "&nbsp;"}
      <span class="dotsep"></span>${ranked.length} holdings · ${accts.filter(a => (a.value || 0) >= 1).length} accounts</div>
    <div class="bk-spark">${areaSpark(hist, realHist && realHist.change != null ? tone(realHist.change) : "")}</div>
    <div class="bk-cap">${realHist && realHist.change != null ? `<span class="${tone(realHist.change)}">${signed(realHist.change, v => "$" + nf2.format(v))} (${pct(realHist.change_pct)})</span> past month${realHist.net_flows ? `, not counting ${money(Math.abs(realHist.net_flows))} moved in or out` : ""}` : "past month"}</div>
    ${tot ? `<div class="alloc thin">${parts.map(q => `<span style="flex-grow:${q.v};background:${q.c}" title="${esc(q.k)} ${(q.v / tot * 100).toFixed(1)}%"></span>`).join("")}</div>` : ""}
    <div class="bk-list">${rows.map(r => `<div class="bk-row"><span class="bk-sym"><i style="background:${symColor[r.symbol] || "var(--line-2)"}"></i>${esc(r.symbol)}</span><span class="bk-w">${tot ? (r.value / tot * 100).toFixed(1) + "%" : ""}</span><span class="bk-v">${money(r.value)}</span><span class="bk-d ${r.dayKnown ? tone(r.day) : ""}">${r.dayKnown ? signed(r.day, v => "$" + nf2.format(v)) : "—"}</span></div>`).join("")}</div>`;
  // Paper book
  const p = paperData || {}, pos = p.positions || [], since = p.start_value ? p.value / p.start_value - 1 : null;
  const spyR = p.spy && p.spy_start ? p.spy / p.spy_start - 1 : null;
  const ph = (p.history || []).map(x => x.value).filter(v => v != null);
  const prows = [...pos].sort((a, b) => (b.value || 0) - (a.value || 0)).slice(0, 4);
  $("ovpaper").innerHTML = `<div class="bk-top"><span class="bk-label">Paper book</span><span class="tag">simulated · not real money</span><span class="bk-open">Open →</span></div>
    <div class="bk-total">${bigMoney(p.value)}</div>
    <div class="bk-sub">${since != null ? `<b class="${tone(since)}">${arrow(since)}${pct(since)}</b> since start` : "&nbsp;"}${spyR != null ? `<span class="dotsep"></span>SPY <span class="${tone(spyR)}">${pct(spyR)}</span> over the same time` : ""}</div>
    <div class="bk-spark">${areaSpark(ph.length > 300 ? ph.filter((_, i) => i % Math.ceil(ph.length / 300) === 0 || i === ph.length - 1) : ph, since != null ? tone(since) : "")}</div>
    <div class="bk-cap">since ${p.history && p.history.length ? esc(new Date(p.history[0].ts).toLocaleDateString(undefined, { month: "short", day: "numeric" })) : "start"} · ${pos.length} positions · ${p.value ? (100 * (p.cash || 0) / p.value).toFixed(0) + "% cash" : ""}</div>
    <div class="bk-list">${prows.map(r => `<div class="bk-row"><span class="bk-sym"><i style="background:var(--line-2)"></i>${esc(r.symbol)}</span><span class="bk-w">${p.value ? (r.value / p.value * 100).toFixed(1) + "%" : ""}</span><span class="bk-v">${money(r.value)}</span><span class="bk-d ${tone(r.pnl_pct)}">${pct(r.pnl_pct)}</span></div>`).join("") || `<div class="muted small">No open positions</div>`}</div>`;
}
document.querySelectorAll(".book").forEach(b => b.onkeydown = e => { if (e.key === "Enter") go(b.dataset.go); });
setInterval(() => { if (view === "overview" && realData) renderBooks(); }, 1000);
function renderOvFlow() { if (mapData) renderFlow($("ovflow"), mapData.wings.filter(w => w.status !== "retired"), true); }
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
let mktLive = null;
function renderMLive(open) {
  const q = (mktLive || {}).quotes || {}, syms = ["SPY", "QQQ", "IWM"].filter(x => q[x] && q[x].price != null);
  if (!syms.length) { $("mlive").innerHTML = ""; return; }
  const newest = Math.max(...syms.map(x => new Date(q[x].time).getTime())), age = Math.max(0, Math.round((Date.now() - newest) / 1000));
  const stale = open && age > 60;
  $("mlive").innerHTML = syms.map(x => kpi(x, num(q[x].price), q[x].pct == null ? "" : `<span class="${tone(q[x].pct)}">${arrow(q[x].pct)}${pct(q[x].pct)}</span> today`, tone(q[x].pct))).join("") +
    kpi("Price feed", open ? (stale ? "⚠ Delayed" : "● Live") : "○ Market closed", (open ? "updated " : "last price ") + (age < 60 ? age + "s ago" : age < 5400 ? Math.round(age / 60) + " min ago" : new Date(newest).toLocaleString()), stale ? "down" : "");
}
function renderMarkets() {
  const s = marketData || {}, t = s.spy_trend || {}, rg = s.regime || {}, m = macroData ? Object.fromEntries(macroData.macro.map(x => [x.series, x])) : {};
  $("mkpis").innerHTML = kpi("Market regime", esc(rg.label || "—"), rg.exposure != null ? `exposure ×${rg.exposure} · confidence ${Math.round((rg.confidence || 0) * 100)}%` : "") +
    kpi("SPY 200-day filter", t.distance == null ? "—" : t.distance > 0 ? "Invested" : "Cash", t.distance == null ? "" : `<span class="${tone(t.distance)}">${pct(t.distance)}</span> vs 200-day`, tone(t.distance)) +
    kpi("Fed funds", m.DFF ? num(m.DFF.value) + "%" : "—", m.DFF ? `${signed(m.DFF.chg_1y || 0, v => v.toFixed(2))} vs 1y` : "") +
    kpi("Inflation (CPI YoY)", m.CPIAUCSL ? num(m.CPIAUCSL.value) + "%" : "—", m.UNRATE ? `unemployment ${num(m.UNRATE.value)}%` : "");
  $("regime").innerHTML = rg.error ? `<div class="err">${esc(rg.error)}</div>` : `<ul style="margin:0 0 0 18px;color:var(--ink-2)">${(rg.rationale || []).map(r => `<li>${esc(r)}</li>`).join("")}</ul>`;
  const agoIso = iso => { if (!iso) return "unknown"; const sec = (Date.now() - new Date(iso).getTime()) / 1000; return !(sec >= 0) || sec < 90 ? "just now" : sec < 5400 ? Math.round(sec / 60) + " min ago" : sec < 129600 ? Math.round(sec / 3600) + " h ago" : Math.round(sec / 86400) + " d ago"; };
  const ageSec = iso => iso ? (Date.now() - new Date(iso).getTime()) / 1000 : Infinity;
  const pl = s.pipeline || {};
  $("mpipe").innerHTML = !marketData ? "" : pl.error ? `<span class="down">⚠ ${esc(pl.error)}</span>` :
    (ageSec(pl.checked_at) > 7200 ? `<span class="down">⚠ The hourly data check last ran ${esc(agoIso(pl.checked_at))}: the JARVIS monitor task may have stopped.</span> ` : "") +
    ((pl.failing || []).length ? `<span class="down">⚠ ${pl.failing.length} of ${pl.total} data checks not fresh:</span> ${pl.failing.map(f => `<b>${esc(f.name)}</b> (${esc(f.detail)})`).join("; ")}` :
      `<span class="up">● All ${pl.total} data checks fresh</span>`) + ` <span class="muted">· checked ${esc(agoIso(pl.checked_at))} · prices refresh after each close, the APEX scan every 30 min, macro every 30 min, earnings daily</span>`;
  const er = s.earnings || {}, when = e => esc(e.date) + (e.timing === "am" ? " · before open" : e.timing === "pm" ? " · after close" : "") + (e.verified ? "" : ` <span class="muted">(tentative)</span>`);
  const erTable = rows => `<table class="t"><tbody>${rows.map(e => `<tr><td class="sym" data-sym="${esc(e.symbol)}">${esc(e.symbol)}</td><td>${when(e)}</td><td class="r">${e.eps_est != null ? "EPS est " + e.eps_est : ""}</td></tr>`).join("")}</tbody></table>`;
  $("earnasof").textContent = er.as_of ? `calendar ${agoIso(er.as_of)}` : "";
  $("earn").innerHTML = er.error ? `<div class="err">${esc(er.error)}</div>` :
    `<div class="small muted" style="margin:0 0 4px">Your holdings</div>${(er.held || []).length ? erTable(er.held) : `<div class="muted small">None report in the next 14 days.</div>`}` +
    `<div class="small muted" style="margin:10px 0 4px">APEX top 25</div>${(er.watch || []).length ? erTable(er.watch) : `<div class="muted small">None report in the next 14 days.</div>`}` +
    `<p class="note">${er.universe ? `${er.count} of ${er.universe} companies on the broker calendar report in this window.` : `No calendar file yet; the thin free feed lists ${er.count || 0} companies, so this may be incomplete.`}</p>`;
  const a = s.apex || {};
  $("apexasof").textContent = a.error ? "" : `job ran ${agoIso(a.checked_at)} · SPY through ${a.prices_through || "?"} · ${a.scored} scored`;
  $("apex").innerHTML = (a.top || []).map((r, i) => `<tr><td class="muted">${i + 1}</td><td class="sym" data-sym="${esc(r.symbol)}">${esc(r.symbol)}${r.flag ? ` <span class="chip down" title="${r.share_check === "mismatch" ? `Measured: the filing's share count is ${num(r.misscale, 1)}x off the listed security's, so market-cap ratios and conviction are distorted` : "Known multi-class name: share count covers one class, so market cap is understated and value ratios and conviction are inflated"}">⚠ share class</span>` : ""}<div class="small ${r.price_current ? "muted" : "down"}">${r.price_current ? "Bar" : "Price unverified"} ${esc(r.bar_date || "unknown")}</div></td><td class="muted">${esc(r.sector || "")}</td><td class="r">${num(r.conviction, 3)}</td><td><div class="bar fill"><i style="width:${Math.round(r.conviction * 100)}%"></i></div></td><td>${(a.held || []).includes(r.symbol) ? "●" : ""}</td></tr>`).join("") || (a.error ? `<tr><td colspan="6" class="err">${esc(a.error)}</td></tr>` : "");
  $("apexnote").innerHTML = a.error ? "" : (ageSec(a.checked_at) > 7200 ? `<span class="down">⚠ The scan last ran ${esc(agoIso(a.checked_at))} (it should run every 30 min).</span> ` : "") +
    `Ranking last changed ${a.as_of ? esc(new Date(a.as_of).toLocaleString()) : "?"}. Each row shows the latest local bar. A job run does not verify individual filings or refresh a cached score. ` +
    (a.floor != null ? `${a.above_floor} names clear the ${a.floor} entry floor; at most 25 are surfaced. ` : "") +
    (a.share_unchecked ? `Share count could not be verified for ${a.share_unchecked} of 25 names (unverified is not a clean bill). ` : "");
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
/* Categorical slots from the validated reference palette, in fixed order. Green and
   red are left out here: on a money page they would read as gain and loss. */
const CAT = { dark: ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef"],
              light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"] };
const catColors = () => CAT[document.documentElement.dataset.theme === "light" ? "light" : "dark"];
let symColor = {};
const bigMoney = x => { if (x == null || isNaN(x)) return "—"; const s = money(x), i = s.lastIndexOf("."); return i < 0 ? s : `${s.slice(0, i)}<span class="cents">${s.slice(i)}</span>`; };
const qtyFmt = q => Number(q).toLocaleString(undefined, { maximumFractionDigits: 4 });
function realLiveTag() {
  const s = realData || {}, el = $("rlive"); if (!el) return;
  if (!s.ts) { $("rlivetxt").textContent = s.error ? "Robinhood unreachable" : "connecting…"; el.classList.add("stale"); return; }
  const age = Math.max(0, Math.round((Date.now() - new Date(s.ts).getTime()) / 1000));
  el.classList.toggle("stale", age > 30 || !!s.error);
  $("rlivetxt").textContent = (age > 30 ? "last updated " : "Live · updated ") + (age < 60 ? age + "s ago" : Math.round(age / 60) + " min ago");
}
setInterval(() => { if (view === "real") realLiveTag(); }, 1000);
/* Allocation across every account: the six largest holdings, then the rest and cash.
   Colour follows the name (alphabetical slot), never its rank. */
function realAlloc(s) {
  const accts = s.accounts || [], by = {}, cash = accts.reduce((a, x) => a + (x.cash || 0), 0);
  accts.forEach(a => { a.positions.forEach(p => { by[p.symbol] = (by[p.symbol] || 0) + (p.value || 0); }); (a.other || []).forEach(o => { by[o.label] = (by[o.label] || 0) + (o.value || 0); }); });
  const ranked = Object.entries(by).filter(([, v]) => v > 0.5).sort((a, b) => b[1] - a[1]);
  const top = ranked.slice(0, 6), rest = ranked.slice(6).reduce((a, [, v]) => a + v, 0);
  const pal = catColors(); symColor = {};
  [...top].sort((a, b) => a[0].localeCompare(b[0])).forEach(([k], i) => symColor[k] = pal[i]);
  const parts = [...top.map(([k, v]) => ({ k, v, c: symColor[k] })), ...(rest > 0.5 ? [{ k: `${ranked.length - 6} more`, v: rest, c: css("--line-2") }] : []), ...(cash > 0.5 ? [{ k: "Cash", v: cash, c: css("--muted") }] : [])];
  return { parts, tot: parts.reduce((a, q) => a + q.v, 0), ranked, by, cash };
}
/* The All / Robinhood / Fidelity tab narrows the whole page, not just the chart:
   keep that broker's accounts and recompute the totals from their positions. */
function realFiltered() {
  const s = realData || {};
  if (typeof pnlBroker === "undefined" || pnlBroker === "all" || !s.accounts) return s;
  const accounts = s.accounts.filter(a => String(a.broker || "").toLowerCase().startsWith(pnlBroker));
  const sum = f => accounts.reduce((t, a) => t + (a.positions || []).reduce((u, p) => u + (f(p) || 0), 0), 0);
  return { ...s, accounts,
    total: s.total == null ? null : accounts.reduce((t, a) => t + (a.value || 0), 0),
    unrealized: sum(p => p.pnl),
    day: sum(p => p.value != null && p.day_pct != null ? p.value - p.value / (1 + p.day_pct) : 0) };
}
function renderReal() {
  const s = realFiltered(), accts = s.accounts || [];
  // Hero: the live total, today's move, and what is open.
  const prevTotal = renderReal.prev; renderReal.prev = s.total;
  $("rtotal").innerHTML = bigMoney(s.total);
  if (prevTotal != null && s.total != null && prevTotal !== s.total) { const el = $("rtotal"); el.classList.remove("flash-up", "flash-down"); void el.offsetWidth; el.classList.add(s.total > prevTotal ? "flash-up" : "flash-down"); }
  const cash = accts.reduce((a, x) => a + (x.cash || 0), 0), base = s.total != null && s.day != null ? s.total - s.day : null;
  $("rsub").innerHTML = s.total == null ? "" :
    `<span>Today <b class="${tone(s.day)}">${signed(s.day || 0, v => "$" + nf2.format(v))}${base ? ` (${pct(s.day / base)})` : ""}</b></span>` +
    `<span>Open P&amp;L <b class="${tone(s.unrealized)}">${signed(s.unrealized || 0, v => "$" + nf2.format(v))}</b></span>` +
    `<span>Cash <b style="color:var(--ink)">${money(cash)}</b></span>`;
  realLiveTag();
  $("rnotes").innerHTML = (s.notes || []).concat(s.error ? [s.error] : []).map(n => `<div class="verdict warn">${esc(n)}</div>`).join("");

  const { parts, tot, ranked, by } = realAlloc(s);
  $("alloccard").hidden = !tot;
  if (tot) {
    $("allocmeta").textContent = `${ranked.length} holdings · ${accts.filter(a => a.value >= 1).length} account${accts.filter(a => a.value >= 1).length === 1 ? "" : "s"}`;
    $("allocbar").innerHTML = parts.map(p => `<span style="flex-grow:${p.v};background:${p.c}" title="${esc(p.k)} ${money(p.v)} (${(p.v / tot * 100).toFixed(1)}%)"></span>`).join("");
    $("alloclegend").innerHTML = parts.map(p => `<span class="al"${by[p.k] != null && p.k !== "Cash" ? ` data-sym="${esc(p.k)}"` : ""}><i style="background:${p.c}"></i><b>${esc(p.k)}</b><span class="w">${(p.v / tot * 100).toFixed(1)}%</span></span>`).join("");
  }

  // Accounts: the ones with money get a card; empty ones are listed in a line.
  const full = accts.filter(a => (a.value || 0) >= 1 || a.positions.length), empty = accts.filter(a => !full.includes(a));
  const badge = sym => `<span class="symbadge" style="background:${symColor[sym] || "var(--line-2)"}">${esc(sym.slice(0, 4))}</span>`;
  $("raccts").innerHTML = full.map(a => `<div class="card acctcard"><div class="accthead"><div><h3>${esc(a.broker)} ${esc(a.name || "")} <span class="muted">${esc(a.number)}</span></h3>
      <div class="muted small">${a.positions.length} position${a.positions.length === 1 ? "" : "s"} · cash ${money(a.cash)}${a.broker === "Fidelity" && a.as_of ? " · holdings as of " + new Date(a.as_of).toLocaleString() : ""}${a.note ? " · " + esc(a.note) : ""}</div></div><div class="v">${money(a.value)}</div></div>
    <div class="tablewrap"><table class="t"><thead><tr><th>Asset</th><th class="r">Price</th><th class="r">Value</th><th class="r">Return</th></tr></thead><tbody>
    ${a.positions.map(p => `<tr class="posrow"><td class="sym" data-sym="${esc(p.symbol)}"><div class="poscell">${badge(p.symbol)}<div>${esc(p.symbol)}<div class="sub">${qtyFmt(p.qty)} sh${p.cost ? " · avg " + money(p.cost) : ""}</div></div></div></td>
      <td class="r" data-f="${esc(a.number + p.symbol)}" data-v="${p.price}">${money(p.price)}<div class="sub ${tone(p.day_pct)}">${p.day_pct == null ? (p.live ? "" : "broker price") : pct(p.day_pct) + " today"}</div></td>
      <td class="r">${money(p.value)}<div class="sub">${a.value && p.value ? (p.value / a.value * 100).toFixed(1) + "% of account" : ""}</div></td>
      <td class="r ${tone(p.pnl)}">${p.pnl == null ? "—" : signed(p.pnl, v => "$" + nf2.format(v))}<div class="sub ${tone(p.pnl_pct)}">${pct(p.pnl_pct)}</div></td></tr>`).join("") || `<tr><td colspan="4" class="muted">No positions</td></tr>`}
    ${(a.other || []).map(o => `<tr class="posrow"><td><div class="poscell">${badge(o.label)}<div>${esc(o.label)}<div class="sub">broker-reported value</div></div></div></td><td class="r muted">—</td><td class="r">${money(o.value)}</td><td class="r muted">—</td></tr>`).join("")}
    </tbody></table></div></div>`).join("") +
    (empty.length ? `<div class="emptyaccts">Also connected, empty: ${empty.map(a => `${esc(a.broker)} ${esc(a.name || "")} ${esc(a.number)} (${money(a.value)})`).join(" · ")}</div>` : "");
  document.querySelectorAll("#raccts td[data-f]").forEach(td => flash(td.dataset.f, +td.dataset.v, td));
  accts.forEach(a => a.positions.forEach(p => heldSyms.add(p.symbol)));
}

/* ------------------------------------------------------------ real-money P&L history */
let pnlRange = "1M", pnlChart = null, pnlSeries = null, barChart = null, barSeries = null;
let pnlBroker = "all", pnlHover = null;
/** The balance and change above the P&L chart: the latest, or (while the mouse
 *  is on the line) the hovered point's, labelled with its time. */
function pnlHeader(value, change, changePct, label) {
  const h = pnlHover || {}, hovering = label != null;
  if (!hovering) { value = h.last; change = h.change; changePct = h.change_pct; }
  $("pnlval").textContent = money(value);
  $("pnlchg").innerHTML = change == null ? "" : `<span class="${tone(change)}">${arrow(change)}${signed(change, v => "$" + nf2.format(v))} (${pct(changePct)})</span> <span class="muted small">${hovering ? esc(label) : h.span}</span>`;
}
try { pnlBroker = localStorage.getItem("jv-pnl-broker") || "all"; } catch (e) {}
try { pnlRange = localStorage.getItem("jv-pnl-range") || "1M"; } catch (e) {}
async function loadPnl() {
  document.querySelectorAll("#pnlbroker button").forEach(b => b.classList.toggle("on", b.dataset.b === pnlBroker));
  let d; try { d = await api("/api/real/history?range=" + pnlRange + "&broker=" + pnlBroker + ($("pnlest").checked ? "&estimate=1" : "")); } catch (e) { $("pnlnote").textContent = "P&L history unavailable"; return; }
  document.querySelectorAll("#pnlrange button").forEach(b => b.classList.toggle("on", b.dataset.r === pnlRange));
  // Days before an account joined the tracker are not a $0 balance: drawing them makes
  // the line look like it leapt from nothing. When an account joined in this range,
  // start the line where the tracked total first reaches a visible share of what it
  // brought in (1%); the note below says the step was a joining, not a gain.
  const raw = d.series || [], joined = Math.max(0, ...(d.flows || []).filter(f => f.kind === "tracking_start").map(f => f.amount));
  const lead = raw.findIndex(p => p.v && p.v >= joined * 0.01);
  const pts = raw.slice(Math.max(0, lead)).map(p => ({ time: localTime(p.t), value: p.v }));
  const last = pts.length ? pts[pts.length - 1].value : null;
  const span = pnlRange === "1D" ? "today" : pnlRange === "ALL" ? "all time" : "past " + pnlRange;
  // What the header's change is measured from (the prior close on 1D), so a point
  // under the mouse reads on the same basis and the last point matches the header.
  pnlHover = { last, span, ref: d.change != null && last != null ? last - d.change : d.baseline ?? (pts[0] || {}).value,
    change: d.change, change_pct: d.change_pct };
  pnlHeader();
  if (!pnlChart) { $("pnlchart").innerHTML = ""; pnlChart = Charts.create($("pnlchart")); pnlChart.applyOptions({ timeScale: { timeVisible: pnlRange === "1D" } });
    // Hovering the line shows that moment's balance and its change, Robinhood-style.
    pnlChart.subscribeCrosshairMove(p => {
      const v = p && p.time && pnlSeries ? p.seriesData.get(pnlSeries) : null;
      if (!v || v.value == null) { pnlHeader(); return; }
      const when = new Date((p.time + new Date(p.time * 1000).getTimezoneOffset() * 60) * 1000);
      const label = pnlRange === "1D" ? when.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" })
        : pnlRange === "1W" || pnlRange === "5D" ? when.toLocaleString([], { weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })
        : when.toLocaleDateString([], { month: "short", day: "numeric", year: "numeric" });
      const ref = pnlHover.ref, chg = ref ? v.value - ref : null;
      pnlHeader(v.value, chg, ref ? chg / ref : null, label);
    });
    // Data can arrive while the page is hidden (width 0), where fitContent fits nothing.
    // Refit the first time the chart actually has a width.
    let wasZero = !$("pnlchart").clientWidth;
    new ResizeObserver(() => { const w = $("pnlchart").clientWidth; if (w && wasZero) { pnlChart.timeScale().fitContent(); barChart && barChart.timeScale().fitContent(); } wasZero = !w; }).observe($("pnlchart")); }
  if (pnlSeries) pnlChart.removeSeries(pnlSeries);
  const up = css("--up"), down = css("--down");
  pnlSeries = d.baseline ? pnlChart.addBaselineSeries({ baseValue: { type: "price", price: d.baseline }, lineWidth: 2, priceLineVisible: false,
      topLineColor: up, topFillColor1: up + "55", topFillColor2: up + "08", bottomLineColor: down, bottomFillColor1: down + "08", bottomFillColor2: down + "55" })
    : pnlChart.addAreaSeries({ lineColor: css("--accent"), topColor: css("--accent") + "40", bottomColor: css("--accent") + "05", lineWidth: 2, priceLineVisible: false });
  // Estimated points (before recording began) are marked on the line.
  pnlSeries.setData(pts);
  const shown = raw.slice(Math.max(0, lead)), firstExact = shown.find(p => p.exact);
  if (firstExact && shown.some(p => !p.exact) && pnlRange !== "1D")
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
  const tstart = (d.flows || []).filter(f => f.kind === "tracking_start");
  if (tstart.length) notes.push(`${tstart.map(f => esc(f.account)).join(", ")} joined the tracker in this range with ${money(tstart.reduce((a, f) => a + f.amount, 0))} already in it. That step in the line is not a gain and is left out of every P&L figure.`);
  if (d.net_flows) notes.push(`P&L excludes ${money(Math.abs(d.net_flows))} of net ${d.net_flows > 0 ? "deposits" : "withdrawals"} in this range (${(d.flows || []).length} transfer${(d.flows || []).length === 1 ? "" : "s"}); the value line still includes them.`);
  $("pnlnote").textContent = notes.join(" ");
}
$("pnlest").onchange = () => loadPnl();
$("pnlbroker").onclick = e => { const b = e.target.closest("button"); if (!b) return; pnlBroker = b.dataset.b; try { localStorage.setItem("jv-pnl-broker", pnlBroker); } catch (e2) {} renderReal.prev = null; renderReal(); loadPnl(); };
$("pnlrange").onclick = e => { const b = e.target.closest("button"); if (!b) return; pnlRange = b.dataset.r; try { localStorage.setItem("jv-pnl-range", pnlRange); } catch (e2) {} loadPnl(); };

/* ------------------------------------------------------------ paper */
let pChart = null, pSeries = [];
const SLEEVES = ["alert", "control"];
let paperSleeve = "alert", cmpChart = null, cmpSeries = {};
try { paperSleeve = localStorage.getItem("jv-paper-sleeve") || "alert"; } catch (e) {}
if (!SLEEVES.includes(paperSleeve)) paperSleeve = "alert";
let signalRequest = 0;
async function loadSignals() {
  const seq = ++signalRequest;
  let data;
  try { data = await api("/api/signal-performance"); } catch { data = null; }
  if (seq !== signalRequest) return;
  const body = $("signalBody"), status = $("signalStatus"), group = $("signalGroup");
  body.hidden = true;
  status.className = "verdict warn";
  const r = data?.report, pairs = r?.exploratory_equal_horizon_pairs;
  if (!pairs?.[5] || !r.horizons || !r.standard_policy) {
    status.textContent = data?.running ? "Calculating outcomes…" : "Daily report unavailable. No performance estimate.";
    return;
  }
  const state = {current:"Latest scheduled report", incomplete:"Missing price history", stale:"Overdue report"};
  status.textContent = (data.error ? "Update failed. " : data.running ? "Refreshing. " : "") +
    (state[data.status] || "Check report") + " · " + new Date(r.as_of).toLocaleString() +
    (pairs[5].complete ? "" : " · No completed five-session pairs yet.");
  if (data.status === "current" && !data.error) status.className = "verdict";
  const p = pairs[5], policy = r.standard_policy;
  const count = v => Number.isSafeInteger(v) && v >= 0 ? v : 0;
  const rate = v => Number.isFinite(v) ? arrow(v) + pct(v) : "—";
  $("signalStats").innerHTML = kpi("Assigned signals", count(p.assigned), "Including refused entries") +
    kpi("5-session pairs", count(p.complete), "Both windows measured") +
    kpi("Earlier minus delayed", rate(p.mean_net_difference), "Mean net difference · 5 sessions") +
    kpi("Standard policy", policy.structural_blocks?.length ? "Blocked" : "Check gates",
        num(policy.gross_assumption_bps, 1) + " bps assumed gross · " + num(policy.required_net_bps, 1) + " bps required net");
  function render() {
    const key = group.value, rows = r.horizons[key];
    $("signalTable").innerHTML = rows ? '<table class="t"><thead><tr><th>Sessions</th>' +
      ["Measured","Pending","Missing","Mean net","vs SPY"].map(h => '<th class="r">'+h+'</th>').join("") +
      '</tr></thead><tbody>' + [1,2,5,10,20].map(h => {
        const x = rows[h] || {};
        return "<tr><td>"+h+"</td>" + [count(x.measured),count(x.pending),count(x.missing_stock)+count(x.missing_spy),
          rate(x.mean_net),rate(x.mean_vs_spy)].map(v => '<td class="r">'+v+'</td>').join("") + "</tr>";
      }).join("") + "</tbody></table>" : "No observations in this group.";
    const reasons = Object.entries(r.first_blockers?.[key] || {});
    $("signalReasons").textContent = reasons.length ? "First recorded reasons may overlap · " +
      reasons.map(([k,n]) => k.replaceAll("_"," ") + " " + n).join(" · ") : "";
  }
  group.onchange = render;
  render();
  $("signalMethod").textContent = "Hypothetical entry at the first open at least five minutes after the event or decision. " +
    "Exit at the selected session’s close. " + num(r.cost_per_side * 10000, 2) +
    " bps per side. Overlapping observations. SPY differences are descriptive. No actual fills or validated edge.";
  body.hidden = false;
}

async function loadTiming() {
  const verdict = $("pverdict"), card = $("pcard");
  verdict.className = "verdict warn";
  let d;
  try { d = await api("/api/timing"); } catch { d = null; }
  if (!d?.sleeves?.alert || !d.sleeves.control) {
    verdict.textContent = "Timing records unavailable or inconsistent. No paired result.";
    card.replaceChildren();
    $("pnote").textContent = "";
    return;
  }
  verdict.textContent = "Collection only. Assigned signals are not completed pairs. A result requires matched fills, costs and the registered evaluation.";
  const side = (label, x) => kpi(label + " missed or unfilled", x.missed ?? 0,
      (x.waiting ?? 0) + " waiting · " + (x.in_window ?? 0) + " in window · " + (x.barrier_skip ?? 0) + " barrier skips · " + (x.unverified ?? 0) + " need fill checks") +
      kpi(label + " signals refused", x.refused ?? "—", "At least one refusal per signal") +
      kpi(label + " signals with fills", x.filled ?? "—", x.open_shares == null ? "No fill ledger" : x.open_shares + " shares still open");
  card.innerHTML = kpi("Assigned signals", d.assigned, d.suppressed + " suppressed · " + d.unbound + " assignments lack source fingerprints") +
    kpi("Missing or late reference", d.reference_issues, d.undocumented + " lack source details · " + d.instant_slots + " zero-duration control slots") +
    side("Alert", d.sleeves.alert) + side("Control", d.sleeves.control);
  $("pnote").textContent = "Latest signal or refusal record " + (d.last_record ? agoIso(d.last_record) : "unavailable") +
    ". Refusals can overlap other counts. Missed windows remain unresolved. Account charts show simulated balances.";
}
async function loadCompare() {
  const d = await api("/api/compare");
  $("cmpsince").textContent = d.since ? new Date(d.since).toLocaleString() + " through " + new Date(d.through).toLocaleString() : "Waiting for two shared five-minute windows";
  const names = { alert: "Alert", control: "Control", spy: "SPY" };
  $("cmpret").innerHTML = ["alert", "control", "spy"].filter(k => d.returns && d.returns[k] != null)
    .map(k => kpi(names[k], `<span class="${tone(d.returns[k])}">${arrow(d.returns[k])}${pct(d.returns[k])}</span>`)).join("");
  if (!cmpChart) { $("cmpchart").innerHTML = ""; cmpChart = Charts.create($("cmpchart")); }
  const colors = { alert: css("--accent"), control: css("--warn"), spy: css("--muted") };
  for (const k of ["alert", "control", "spy"]) {
    const pts = ((d.series || {})[k] || []).map(p => ({ time: localTime(Math.floor(new Date(p.ts).getTime() / 1000)), value: p.v }));
    const dedup = pts.filter((p, i) => i === 0 || p.time > pts[i - 1].time);
    if (!cmpSeries[k]) cmpSeries[k] = cmpChart.addLineSeries({ color: colors[k], lineWidth: 2, priceLineVisible: false, lastValueVisible: true });
    cmpSeries[k].setData(dedup);
  }
  cmpChart.timeScale().fitContent();
}
$("psleeve").onclick = e => { const b = e.target.closest("button"); if (!b) return; paperSleeve = b.dataset.s; try { localStorage.setItem("jv-paper-sleeve", paperSleeve); } catch (e2) {} paperView = null; renderPaper(); refresh(true); };
let paperView = null;
const DIM_SHORT = { valuation: "Value", quality: "Quality", growth: "Growth", trend: "Trend", options_risk: "Options", crowding: "Crowding" };
async function loadWhy(syms) {
  const sleeve = paperSleeve;
  const d = await api("/api/apex/why?symbols=" + encodeURIComponent(syms));
  if (sleeve !== paperSleeve || loadWhy.key !== sleeve + syms) return;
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
  $("pcardtitle").textContent = "Timing study coverage";
  const syms = ((paperView || {}).positions || []).map(p => p.symbol).sort().join(",");
  if (syms && (loadWhy.key !== paperSleeve + syms || Date.now() - (loadWhy.at || 0) > 600000)) {
    loadWhy.key = paperSleeve + syms; loadWhy.at = Date.now(); safe(() => loadWhy(syms));
  }
  const fz = (paperView || {}).feasibility;
  $("pfeascard").hidden = false;
  if (!fz) {
    $("pfeasmeta").textContent = "Account value missing or stale";
    $("pfeas").textContent = "Cannot compare whole-share sizes.";
  }
  if (fz) {
    $("pfeasmeta").textContent = `${money(fz.nav)} Agentic account (${agoIso(fz.as_of)}) · ${fz.feasible}/${fz.total} fit share and notional limits · ${fz.weight_kept == null ? "—" : Math.round(fz.weight_kept * 100) + "%"} of invested weight kept. Stops and portfolio risk unchecked.`;
    $("pfeas").innerHTML = `<div class="tablewrap"><table class="t"><thead><tr><th>Symbol</th><th class="r">Paper weight</th><th class="r">Shares at real size</th><th class="r">Real weight</th><th>Why not</th></tr></thead><tbody>${fz.positions.map(p => `<tr><td>${esc(p.symbol)}</td><td class="r">${pct(p.paper_weight)}</td><td class="r ${p.feasible ? "" : "down"}">${p.shares}${p.feasible ? "" : " ✕"}</td><td class="r">${pct(p.real_weight)}</td><td class="muted small">${esc(p.reason || "")}</td></tr>`).join("")}</tbody></table></div>`;
  }
  const s = paperView || {};
  if (s.value == null || s.sleeve !== paperSleeve) {
    for (const id of ["pkpis", "ppos", "porders", "pwhy", "pwhymeta", "pwhystatus"]) $(id).replaceChildren();
    $("pmeta").textContent = paperView ? "Selected paper account unavailable" : "Loading paper account";
    pSeries.forEach(x => pChart.removeSeries(x)); pSeries = [];
    loadWhy.key = null;
    return;
  }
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
  $("porders").innerHTML = (s.orders || []).length ? `<table class="t"><thead><tr><th>Symbol</th><th>Side</th><th class="r">Qty</th><th class="r">Filled</th><th class="r">Limit</th><th>Status</th></tr></thead><tbody>${s.orders.map(o => `<tr><td>${esc(o.symbol)}</td><td>${esc(o.side)}</td><td class="r">${esc(o.total_quantity)}</td><td class="r">${esc(o.filled_quantity)}</td><td class="r">${esc(o.limit_price)}</td><td>${esc(o.status)}</td></tr>`).join("")}</tbody></table>` : `<div class="muted">No open orders</div>`;
  const hist = (s.history || []).filter(h => h.value != null);
  if (hist.length > 1 && hist[0].value > 0) {
    if (!pChart) { $("pchart").innerHTML = ""; pChart = Charts.create($("pchart")); pChart.applyOptions({ localization: { priceFormatter: v => v.toFixed(2) } }); }
    pSeries.forEach(x => pChart.removeSeries(x)); pSeries = [];
    const v0 = hist[0].value, s0 = (hist.find(h => h.spy) || {}).spy, seen = new Set();
    const pts = key => hist.filter(h => h[key] != null).map(h => ({ time: localTime(Math.floor(Date.parse(h.ts) / 1000)), value: 100 * h[key] / (key === "value" ? v0 : s0) })).filter(p => !seen.has(key + p.time) && seen.add(key + p.time));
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
    $("bprereg").onclick = () => { openChat(); chatInput().value = "Draft a pre-registration (do NOT register it) for a proper test of this exploratory result: " + JSON.stringify(r.spec) + ". Stats: " + JSON.stringify(r.stats); };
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
async function loadMap() { mapData = await api("/api/map"); renderMap(); renderOvFlow(); }
function mapAttention(w) { return w.open.length > 0 || w.stale || w.status === "dormant"; }
function mapVisible(w) {
  const q = ($("mapq").value || "").trim().toLowerCase();
  if (q && !(w.name + " " + w.id + " " + w.summary + " " + w.files.join(" ")).toLowerCase().includes(q)) return false;
  if (mapFilter === "live") return w.status === "active" || w.status === "gated";
  if (mapFilter === "attention") return mapAttention(w);
  if (mapFilter === "retired") return w.status === "retired";
  return true;
}
/* The map as a flow diagram ("food web"): every wing is a box, and an arrow runs
   from a wing to each wing it hands its output to (`feeds` in jarvis_map.yaml).
   Main stages are columns left to right; the research loop and the platform are
   bands below. State is always written in words, never colour alone. */
function flowNode(w) {
  const bits = [];
  if (w.status !== "active") bits.push(esc(MAP_STATUS[w.status] || w.status));
  if (w.verdict !== "tool") bits.push(`<span class="${w.verdict === "tested_failed" ? "bad" : w.verdict === "adopted" ? "good" : ["in_test", "partly_supported"].includes(w.verdict) ? "warnt" : ""}">${esc(MAP_VERDICT[w.verdict] || w.verdict)}</span>`);
  if (!bits.length) bits.push(`${w.n_files} files`);
  const flag = w.open.length || w.stale ? `<span class="flag" title="${esc([w.open.length ? w.open.length + " open item" + (w.open.length > 1 ? "s" : "") : "", w.stale ? "in use but untouched 30+ days" : ""].filter(Boolean).join(" · "))}">${w.open.length || "!"}</span>` : "";
  return `<button type="button" class="node s-${esc(w.status)}${mapSel === w.id ? " sel" : ""}" data-w="${esc(w.id)}" title="${esc(w.summary)}">
    <span class="nd"></span><span class="nt"><span class="nn">${esc(w.name)}</span><span class="nm">${bits.join(" · ")}</span></span>${flag}</button>`;
}
/* The full Map page draws the same graph as a "metro line": one row per stage on
   a vertical spine, wide cards that never wrap to four lines, and links drawn only
   for the part under the pointer. The Overview keeps the compact column view. */
function renderMetro(el, wings) {
  const stages = mapData.stages, byId = Object.fromEntries(mapData.wings.map(w => [w.id, w]));
  const row = s => {
    const ws = wings.filter(w => w.stage === s.id); if (!ws.length && MAP_SIDE.includes(s.id)) return "";
    const mm = /^(\d+)\s+(.*)$/.exec(s.name) || [null, "", s.name];
    const side = MAP_SIDE.includes(s.id), live = ws.some(w => w.status === "active" || w.status === "gated");
    const label = s.id === "research" ? "Research loop" : mm[2];
    let back = "";
    if (s.id === "research") {   // where the loop feeds back into the main line
      const into = [...new Set(ws.flatMap(w => w.feeds || []))].map(t => byId[t]).filter(t => t && !MAP_SIDE.includes(t.stage));
      if (into.length) back = `<div class="mback">feeds back into ${into.map(t => `<button type="button" class="mchip" data-w="${esc(t.id)}">${esc(t.name)}</button>`).join("")}</div>`;
    }
    return `<div class="mrow${side ? " aux s-" + esc(s.id) : ""}">
      <div class="mstop"><span class="mdot${live ? " live" : ""}">${mm[1] ? esc(mm[1]) : side ? (s.id === "research" ? "↺" : "·") : "in"}</span></div>
      <div class="mlabel"><b>${esc(label)}</b><span>${esc(s.question)}</span>${back}</div>
      <div class="mnodes">${ws.map(flowNode).join("") || `<span class="fempty">nothing in this filter</span>`}</div></div>`;
  };
  el.classList.add("metro"); el.classList.remove("compact");
  el.innerHTML = `<svg class="fedges" aria-hidden="true"><defs><marker id="ah-${el.id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z"/></marker></defs></svg>
    <div class="mspine" aria-hidden="true"><i></i></div>${stages.map(row).join("")}`;
  const shown = new Set(wings.map(w => w.id));
  el._edges = []; wings.forEach(w => (w.feeds || []).forEach(t => shown.has(t) && el._edges.push([w.id, t])));
  el._draw = drawMetroEdges; drawMetroEdges(el);
  el.querySelectorAll(".node, .mchip").forEach(n => {
    n.onclick = () => mapShow(n.dataset.w);
    n.onmouseenter = () => flowFocus(el, n.dataset.w); n.onfocus = () => flowFocus(el, n.dataset.w);
    n.onmouseleave = () => flowFocus(el, null); n.onblur = () => flowFocus(el, null);
  });
  if (!el._ro) { el._ro = new ResizeObserver(() => (el._draw || drawEdges)(el)); el._ro.observe(el); }
}
/* Links for the metro view: down the line as a soft S-curve; anything that runs
   back up (the research loop) arcs out along the right-hand margin. Hidden until
   a part is hovered, so the resting map is calm. */
function drawMetroEdges(el) {
  const svg = el.querySelector(".fedges"); if (!svg || !el._edges) return;
  const box = el.getBoundingClientRect(), R = {};
  el.querySelectorAll(".node").forEach(n => { const r = n.getBoundingClientRect(); R[n.dataset.w] = { l: r.left - box.left, r: r.right - box.left, t: r.top - box.top, b: r.bottom - box.top, cx: (r.left + r.right) / 2 - box.left, cy: (r.top + r.bottom) / 2 - box.top }; });
  // Size to the content box, not scrollHeight: scrollHeight counts the svg itself
  // and would grow the scroll area on every redraw.
  svg.setAttribute("width", el.clientWidth); svg.setAttribute("height", el.clientHeight);
  const edgeX = el.clientWidth - 10;
  svg.querySelectorAll("path.e").forEach(p => p.remove());
  svg.insertAdjacentHTML("beforeend", el._edges.map(([f, t]) => {
    const a = R[f], b = R[t]; if (!a || !b) return "";
    let d, kind = "fwd";
    if (b.t > a.b - 2) { const dy = Math.max(18, (b.t - a.b) / 2); d = `M${a.cx} ${a.b} C${a.cx} ${a.b + dy} ${b.cx} ${b.t - dy} ${b.cx} ${b.t - 2}`; }
    else if (Math.abs(a.cy - b.cy) < 4) { const y = a.b + 18; d = `M${a.cx} ${a.b} C${a.cx} ${y} ${b.cx} ${y} ${b.cx} ${b.b + 2}`; kind = "back"; }
    else { d = `M${a.r} ${a.cy} C${edgeX} ${a.cy} ${edgeX} ${b.cy} ${b.r + 2} ${b.cy}`; kind = "back"; }
    return `<path class="e ${kind} skip" data-f="${esc(f)}" data-t="${esc(t)}" d="${d}" marker-end="url(#ah-${el.id})"/>`;
  }).join(""));
}
function renderFlow(el, wings, compact) {
  if (!el || !mapData) return;
  if (!compact) return renderMetro(el, wings);
  el._draw = drawEdges; el.classList.remove("metro");
  const stages = mapData.stages, main = stages.filter(s => !MAP_SIDE.includes(s.id));
  const col = s => { const mm = /^(\d+)\s+(.*)$/.exec(s.name) || [null, "", s.name], ws = wings.filter(w => w.stage === s.id);
    return `<div class="fcol"><div class="fhead" title="${esc(s.question)}">${mm[1] ? `<span class="fnum">${esc(mm[1])}</span>` : `<span class="fnum in">in</span>`}<span>${esc(mm[2])}</span></div>
      ${compact ? "" : `<div class="fq">${esc(s.question)}</div>`}<div class="fnodes">${ws.map(flowNode).join("") || `<span class="fempty">—</span>`}</div></div>`; };
  const band = s => { const ws = wings.filter(w => w.stage === s.id); if (!ws.length) return "";
    return `<div class="fband b-${esc(s.id)}"><div class="fbandhead"><b>${esc(s.id === "research" ? "Research loop" : s.name)}</b><span>${esc(s.question)}</span></div><div class="fnodes row">${ws.map(flowNode).join("")}</div></div>`; };
  el.classList.toggle("compact", !!compact);
  el.innerHTML = `<svg class="fedges" aria-hidden="true"><defs><marker id="ah-${el.id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L8 4 L0 8 z"/></marker></defs></svg>
    <div class="fcols" style="grid-template-columns:repeat(${main.length},minmax(0,1fr))">${main.map(col).join("")}</div>
    ${stages.filter(s => MAP_SIDE.includes(s.id)).map(band).join("")}`;
  const shown = new Set(wings.map(w => w.id));
  el._edges = []; wings.forEach(w => (w.feeds || []).forEach(t => shown.has(t) && el._edges.push([w.id, t])));
  drawEdges(el);
  el.querySelectorAll(".node").forEach(n => {
    n.onclick = () => mapShow(n.dataset.w);
    n.onmouseenter = () => flowFocus(el, n.dataset.w); n.onfocus = () => flowFocus(el, n.dataset.w);
    n.onmouseleave = () => flowFocus(el, null); n.onblur = () => flowFocus(el, null);
  });
  if (!el._ro) { el._ro = new ResizeObserver(() => (el._draw || drawEdges)(el)); el._ro.observe(el); }
}
function drawEdges(el) {
  const svg = el.querySelector(".fedges"); if (!svg || !el._edges) return;
  const box = el.getBoundingClientRect(), R = {};
  el.querySelectorAll(".node").forEach(n => { const r = n.getBoundingClientRect(); R[n.dataset.w] = { l: r.left - box.left, r: r.right - box.left, t: r.top - box.top, b: r.bottom - box.top, cx: (r.left + r.right) / 2 - box.left, cy: (r.top + r.bottom) / 2 - box.top }; });
  svg.setAttribute("width", el.scrollWidth); svg.setAttribute("height", el.scrollHeight);
  const fc = el.querySelector(".fcol"), colW = fc ? fc.getBoundingClientRect().width : 100;
  const paths = el._edges.map(([f, t]) => {
    const a = R[f], b = R[t]; if (!a || !b) return "";
    let d, kind = "fwd";
    // The spine (next column, the learning loop) is always drawn; longer links appear on hover.
    const spine = (b.l >= a.r && b.l - a.r < colW * 0.9) || f === "journal-review" || t === "scanner" && f === "research-governance";
    if (b.l >= a.r + 6) {                       // forward: right edge to left edge
      const dx = Math.max(24, (b.l - a.r) / 2);
      d = `M${a.r} ${a.cy} C${a.r + dx} ${a.cy} ${b.l - dx} ${b.cy} ${b.l - 2} ${b.cy}`;
    } else if (b.t >= a.b) {                    // down (into the research band)
      const dy = Math.max(24, (b.t - a.b) / 2);
      d = `M${a.cx} ${a.b} C${a.cx} ${a.b + dy} ${b.cx} ${b.t - dy} ${b.cx} ${b.t - 2}`; kind = "down";
    } else if (a.t >= b.b) {                    // up: what research feeds back in
      const dy = Math.max(24, (a.t - b.b) / 2);
      d = `M${a.cx} ${a.t} C${a.cx} ${a.t - dy} ${b.cx} ${b.b + dy} ${b.cx} ${b.b + 2}`; kind = "back";
    } else {                                    // same row, leftward: loop around below
      const y = Math.max(a.b, b.b) + 22;
      d = `M${a.cx} ${a.b} C${a.cx} ${y} ${b.cx} ${y} ${b.cx} ${b.b + 2}`; kind = "back";
    }
    return `<path class="e ${kind}${spine ? "" : " skip"}" data-f="${esc(f)}" data-t="${esc(t)}" d="${d}" marker-end="url(#ah-${el.id})"/>`;
  }).join("");
  svg.querySelectorAll("path.e").forEach(p => p.remove());
  svg.insertAdjacentHTML("beforeend", paths);
}
function flowFocus(el, id) {
  el.classList.toggle("focus", !!id);
  const near = new Set(id ? [id] : []);
  el.querySelectorAll("path.e").forEach(p => { const on = !!id && (p.dataset.f === id || p.dataset.t === id); p.classList.toggle("hot", on); if (on) { near.add(p.dataset.f); near.add(p.dataset.t); } });
  el.querySelectorAll(".node").forEach(n => n.classList.toggle("hot", near.has(n.dataset.w)));
  el.querySelectorAll(".mrow").forEach(r => r.classList.toggle("hot", !!id && [...r.querySelectorAll(".node")].some(n => near.has(n.dataset.w))));
}
function renderMap() {
  const m = mapData; if (!m) return;
  const W = m.wings, cnt = f => W.filter(f).length, open = W.reduce((a, w) => a + w.open.length, 0);
  $("mapkpis").innerHTML = `<span><b>${W.length}</b>parts</span><span><b>${cnt(w => w.status === "active")}</b>in use</span>` +
    `<span><b>${cnt(w => w.verdict === "tested_failed")}</b>ideas tested and rejected</span><span><b>${open}</b>open items</span>` +
    `<span><b class="${m.unmapped.length ? "down" : ""}">${m.unmapped.length}</b>files without a home</span>`;
  $("mapissues").innerHTML = m.errors.length ? `<div class="verdict bad"><b>The map is out of step with the code.</b> ${m.errors.slice(0, 6).map(esc).join(" · ")}${m.errors.length > 6 ? ` · and ${m.errors.length - 6} more` : ""}</div>` : "";
  $("mapmeta").textContent = `checked ${m.generated}, map edited ${m.updated}`;
  renderFlow($("mapflow"), W.filter(mapVisible), false);
  $("maplegend").innerHTML = `<span class="lgn s-active"><i></i>in use</span><span class="lgn s-gated"><i></i>gated: needs your approval</span>` +
    `<span class="lgn s-dormant"><i></i>dormant</span><span class="lgn s-retired"><i></i>retired, kept as history</span><span class="lgn flagk"><i>2</i>open items</span>` +
    `<span class="lge"><i></i>hands its output to</span><span class="lge back"><i></i>feeds back from research</span>`;
  const sel = $("mapwing"); if (!sel.options.length) {
    sel.innerHTML = m.stages.map(s => `<optgroup label="${esc(s.name)}">${W.filter(w => w.stage === s.id && w.status !== "retired").map(w => `<option value="${esc(w.id)}">${esc(w.name)}</option>`).join("")}</optgroup>`).join("") +
      `<option value="__new">A new wing (needs a reason)</option>`;
  }
}
function mapShow(id, scroll = true) {
  const w = mapData.wings.find(x => x.id === id); if (!w) return;
  mapSel = id; document.querySelectorAll(".flow .node").forEach(b => b.classList.toggle("sel", b.dataset.w === id));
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
  $("mapclose").onclick = () => { el.hidden = true; mapSel = null; document.querySelectorAll(".flow .node.sel").forEach(b => b.classList.remove("sel")); };
  $("mapwork").onclick = () => mapChat(`Work on the JARVIS wing "${w.name}" (id ${w.id}, stage ${stage}). Read its entry in jarvis_map.yaml and its main files first (${w.files.slice(0, 10).join(", ")}${w.files.length > 10 ? ", …" : ""}). Extend this wing rather than starting something new: any new module goes into this wing's files in jarvis_map.yaml, and scripts/build_jarvis_map.py --check must pass.${w.open.length ? " Its open items: " + w.open.join(" | ") : ""}\n\nWhat I want to do: `);
  $("mapstatus").onclick = () => mapChat(`Give me a short status report on the JARVIS wing "${w.name}" (id ${w.id}): what it does today, whether the current workflow uses it, its research verdict, and what is open. Read jarvis_map.yaml and the code; change nothing.`);
  el.scrollTop = 0;  // a drawer: nothing on the page moves
}
document.addEventListener("keydown", e => { if (e.key === "Escape" && !$("mapdetail").hidden) $("mapclose").click(); });
function mapChat(prompt) { newChat(); const t = chatInput(); t.value = prompt; t.focus(); t.setSelectionRange(t.value.length, t.value.length); }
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
  if (!$("cbtns").innerHTML) $("cbtns").innerHTML = Object.entries(c.actions).map(([k, v]) => `<button class="btn${k.startsWith("pause") ? " danger" : " ghost"}" data-a="${k}">${esc(v)}</button>`).join("");
  document.querySelectorAll("#cbtns button").forEach(b => b.onclick = () => runAction(b.dataset.a, b.textContent));
  setActionsBusy(!!jobTimer);
  // Disabled tasks are muted, not red: most are the retired Webull book, off on purpose.
  const stateCls = s => s === "Ready" || s === "Running" ? "up" : s === "Disabled" ? "muted" : "down";
  const resultCls = t => t.result === 0 || t.result == null ? "" : t.state === "Disabled" ? "muted" : "down";
  $("ctasks").innerHTML = (c.tasks || []).map(t => `<tr><td>${esc(t.name)}</td><td class="${stateCls(t.state)}">${t.state === "Disabled" ? "○" : "●"} ${esc(t.state)}</td><td class="mono small">${esc(t.last || "never")}</td><td class="mono small">${esc(t.next || "—")}</td><td class="r mono ${resultCls(t)}">${esc(t.result_text || (t.result ?? ""))}</td></tr>`).join("")
    || `<tr><td colspan="5" class="muted">No JARVIS scheduled tasks found.</td></tr>`;
}
function setActionsBusy(busy) { document.querySelectorAll("#cbtns button").forEach(b => { b.disabled = busy; }); }
function endJob() { clearInterval(jobTimer); jobTimer = null; setActionsBusy(false); }
async function runAction(name, label) {
  if (jobTimer) return;  // one action at a time (the server refuses a second as well)
  if (name.startsWith("pause") && !confirm(`${label}?\n\nThe scheduled task is disabled and stays off until you enable it again in Windows Task Scheduler.`)) return;
  setActionsBusy(true);
  try {
    const r = await (await post("/api/action", { name })).json();
    if (r.error) throw new Error(r.error);
    jobId = r.id; $("cjobname").textContent = label; $("cjob").textContent = "starting…";
    clearInterval(jobTimer); jobTimer = setInterval(pollJob, 1500);
  } catch (e) { $("cjob").textContent = "Could not start: " + e.message; endJob(); }
}
async function pollJob() {
  if (!jobId) return;
  try {
    const j = await api("/api/job/" + jobId);
    if (j.error) throw new Error(j.error);
    $("cjob").textContent = (j.lines || []).join("\n") + (j.running ? "\n… running" : "\n\n— finished, exit code " + j.code + (j.code === 0 ? " (ok)" : " (FAILED)"));
    $("cjob").scrollTop = 1e9;
    if (!j.running) { endJob(); last.controls = 0; loadControls(); }
  } catch (e) {
    // The job is gone (the server restarted) or the server is unreachable: stop polling, say so.
    $("cjob").textContent += "\n\n— lost contact with this job (" + e.message + "). It may have finished or been cut off by a restart; check the task list.";
    endJob();
  }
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
  $("symask").onclick = () => { openChat(); chatInput().value = `Give me a concise analysis of ${sym}: what it does, recent news, trend, valuation vs peers, and the main risks. Use JARVIS's data where it has it.`; };
  await symChart.load("1D");
  $("symfund").innerHTML = f ? kpi("APEX conviction", f.conviction == null ? "—" : num(f.conviction, 3), "ranking of evidence, not a forecast") + kpi("P/E", f.pe == null ? "—" : num(f.pe, 1)) + kpi("ROE", pctv(f.roe)) + kpi("Operating margin", pctv(f.margin)) + kpi("Revenue growth", `<span class="${tone(f.growth)}">${pctv(f.growth)}</span>`) + kpi("Debt / equity", f.debt_equity == null ? "—" : num(f.debt_equity)) + kpi("vs 200-day avg", `<span class="${tone(f.vs_sma200)}">${pctv(f.vs_sma200)}</span>`) + kpi("Volatility (1y)", pctv(f.volatility))
    : `<div class="card muted">${esc(sym)} is outside JARVIS's fundamentals universe (ETFs, funds and new listings usually are). Chart and news still work.</div>`;
  $("symnews").innerHTML = (d.news || []).map(newsItem).join("") || `<div class="muted">No recent headlines.</div>`;
}

/* ------------------------------------------------------------ chat: agents, panes, history */
/* Each pane shows one agent: a Claude Code session that keeps working on the PC
   whether or not a pane is watching. Up to two panes sit side by side; the
   Agents list shows every agent, working or done. The server runs the turns
   (/api/agents/*); a pane only polls for new events. */
function md(t) {
  let h = esc(t);
  h = h.replace(/```([\w-]*)[ \t]*\n([\s\S]*?)```/g, (m, l, c) => `<pre data-lang="${l.toLowerCase()}"><code>${c.replace(/\n$/, "")}</code></pre>`);
  h = h.replace(/^#{1,4} (.+)$/gm, "<strong>$1</strong>");
  h = h.replace(/`([^`\n]+)`/g, "<code>$1</code>").replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>").replace(/\[([^\]]+)\]\((https?:[^)\s]+)\)/g, '<a href="$2" target="_blank" rel="noopener">$1</a>');
  return h.replace(/\n/g, "<br>").replace(/<pre data-lang="([\w-]*)"><code>([\s\S]*?)<\/code><\/pre>/g, (m, l, c) => codeBlock(l, c.replace(/<br>/g, "\n")));
}
/* A code block with a Copy button; shell blocks also get Open PowerShell, which
   opens a window on the PC. Nothing is ever run for the operator: they paste it. */
const SHELL_LANGS = ["powershell", "ps", "ps1", "pwsh", "shell", "sh", "bash", "cmd", "bat", "console"];
function codeBlock(lang, html) {
  const shell = SHELL_LANGS.includes(lang);
  return `<div class="codeblk"><div class="codebar"><span>${esc(lang || "code")}</span><button type="button" class="cbtn ccopy">Copy</button>${shell ? `<button type="button" class="cbtn cterm" title="Opens PowerShell on the PC, in the JARVIS folder. It does not run the command.">Open PowerShell</button>` : ""}</div><pre><code>${html}</code></pre></div>`;
}
async function copyText(text) {
  try { await navigator.clipboard.writeText(text); return true; } catch (e) {}
  const t = document.createElement("textarea"); t.value = text; t.style.position = "fixed"; t.style.opacity = "0"; document.body.appendChild(t); t.select();
  let ok = false; try { ok = document.execCommand("copy"); } catch (e) {} t.remove(); return ok;
}
document.addEventListener("click", async e => {
  const b = e.target.closest(".codeblk .cbtn"); if (!b) return;
  const code = b.closest(".codeblk").querySelector("code").textContent;
  if (b.classList.contains("ccopy")) {
    const ok = await copyText(code); b.textContent = ok ? "Copied" : "Copy failed"; setTimeout(() => b.textContent = "Copy", 1500);
  } else {
    await copyText(code);
    let r; try { r = await (await post("/api/terminal/open", {})).json(); } catch (err) { r = { error: err.message }; }
    toast(r.error ? r.error : "PowerShell opened on the PC; the command is copied: right-click or Ctrl+V to paste, then Enter.");
  }
});
const SUGGEST = ["What moved the market today?", "How are my real positions doing?", "Explain today's macro picture", "Add a new card to the Overview page", "Backtest QQQ with a 200-day filter since 2010"];
const shortTool = n => n.replace(/^mcp__[^_]+__/, "");
const toolLine = tools => tools.length ? `<div class="tool">⚙ ${esc(tools.slice(-6).map(shortTool).join(" · "))}${tools.length > 6 ? " +" + (tools.length - 6) : ""}</div>` : "";
const when = t => t ? new Date(t).toLocaleString([], { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }) : "";
const STATUS = { working: "Working", idle: "Done", error: "Stopped with an error" };

/* ---- models: the list comes from /api/chat/meta; the choice is per pane and
   remembered as the default for new panes. "" is Claude Code's own default. */
let MODELS = [{ id: "", label: "Claude default", provider: "claude" }];
const PROVIDERS = { claude: "Claude", codex: "GPT (ChatGPT plan)" };
function modelLabel(id) {
  const m = MODELS.find(x => x.id && x.id === id); if (m) return m.label;
  const g = /claude-(\w+)-(\d+)-(\d+)/.exec(id || ""); if (g) return `${g[1][0].toUpperCase()}${g[1].slice(1)} ${g[2]}.${g[3]}`;
  const o = /^gpt-([\d.]+)-(\w+)$/.exec(id || ""); return o ? `GPT-${o[1]}-${o[2][0].toUpperCase()}${o[2].slice(1)}` : (id || "");
}
const providerOf = id => (MODELS.find(m => m.id === (id || "")) || {}).provider || (/^gpt-/.test(id || "") ? "codex" : "claude");
/* Effort: how hard the model thinks on this pane's next message (Claude Code's
   --effort, Codex's model_reasoning_effort). "" leaves the model's own default.
   Mirrors CHAT_EFFORTS in web_features.py, which refuses anything else. */
const EFFORTS = [["", "Default effort"], ["low", "Low effort"], ["medium", "Medium effort"],
  ["high", "High effort"], ["xhigh", "Extra-high effort"], ["max", "Max effort"]];
function fillEfforts(sel, chosen) {
  let pick = chosen; if (pick == null) try { pick = localStorage.getItem("jv-effort") || ""; } catch (e) { pick = ""; }
  sel.innerHTML = EFFORTS.map(([id, label]) => `<option value="${id}">${label}</option>`).join("");
  sel.value = EFFORTS.some(([id]) => id === pick) ? pick : "";
}
function fillModels(sel, chosen) {
  let pick = chosen; if (pick == null) try { pick = localStorage.getItem("jv-model") || ""; } catch (e) { pick = ""; }
  // Panes are built before /api/chat/meta answers: until then keep a saved choice
  // as its own option, so a reload does not reset it to the default.
  const list = MODELS.length > 1 || !pick ? MODELS : [...MODELS, { id: pick, label: modelLabel(pick), provider: providerOf(pick) }];
  const groups = [...new Set(list.map(m => m.provider || "claude"))];
  sel.innerHTML = groups.map(g => `<optgroup label="${esc(PROVIDERS[g] || g)}">${list.filter(m => (m.provider || "claude") === g).map(m => `<option value="${esc(m.id)}">${esc(m.label)}</option>`).join("")}</optgroup>`).join("");
  sel.value = list.some(m => m.id === pick) ? pick : "";
}
const whoTag = label => label ? `<div class="who">${esc(label)}</div>` : "";
/* The reply's last line "SUGGEST: …" is the likely next message; it is never shown
   as text. While streaming, a half-written tail of that line is hidden too. */
function stripSuggest(t) {
  t = (t || "").trim();
  const i = t.lastIndexOf("\n"), last = t.slice(i + 1).replace(/^[\s`*_]+/, "").toUpperCase();
  const hide = last.startsWith("SUGGEST:") || (last.length >= 2 && "SUGGEST:".startsWith(last));
  return hide ? t.slice(0, Math.max(0, i)).trim() : t;
}

/* ---- usage: the plan's 5-hour and weekly windows, as Claude Code last reported them */
function usageBar(label, w) {
  if (!w || w.pct == null) return `<div class="ubar" title="Not reported yet: it appears after the next reply"><span class="ul">${label}</span><span class="utrack"><i style="width:0"></i></span><span class="uv muted">—</span></div>`;
  const p = Math.max(0, Math.min(100, +w.pct)), lvl = p >= 90 ? "hi" : p >= 70 ? "mid" : "";
  const reset = w.resets_at ? new Date(w.resets_at * 1000) : null;
  const rs = reset ? (reset - Date.now() < 864e5 ? reset.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : reset.toLocaleDateString([], { weekday: "short", hour: "numeric" })) : "";
  const upd = w.updated ? "updated " + new Date(w.updated * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }) + (w.source ? " · " + w.source : "") : "";
  return `<div class="ubar ${lvl}" title="${esc(upd)}"><span class="ul">${label}</span><span class="utrack"><i style="width:${p}%"></i></span><span class="uv">${Math.round(p)}%${rs ? `<span class="muted"> · resets ${esc(rs)}</span>` : ""}</span></div>`;
}
let usageAt = 0;
async function refreshUsage(force = true) {
  if (!force && Date.now() - usageAt < 60000) return; usageAt = Date.now();
  let m; try { m = await api("/api/chat/meta"); } catch (e) { return; }
  if (Array.isArray(m.models) && m.models.length && JSON.stringify(m.models) !== JSON.stringify(MODELS)) { MODELS = m.models; panes.forEach(p => fillModels(p.modelSel, p.modelSel.value)); }
  const u = m.usage || {};
  $("chatusage").innerHTML = `<div class="urow"><span class="uprov">Claude</span>${usageBar("5-hour", u.five_hour)}${usageBar("Weekly", u.seven_day)}</div>`
    + `<div class="urow"><span class="uprov">GPT</span>${usageBar("5-hour", u.gpt_five_hour)}${usageBar("Weekly", u.gpt_weekly)}</div>`;
}

/* ---- dictation: the browser's own speech recognition (Chrome and Edge send the
   audio to Google or Microsoft to transcribe; nothing goes through JARVIS). */
const MIC_SVG = `<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="9" y="3" width="6" height="11" rx="3"/><path d="M5 11a7 7 0 0 0 14 0M12 18v3"/></svg>`;
const Dictation = {
  SR: window.SpeechRecognition || window.webkitSpeechRecognition, rec: null, pane: null,
  supported() { return !!this.SR && window.isSecureContext; },
  toggle(p) { if (this.pane === p) this.stop(p); else this.start(p); },
  start(p) {
    if (!this.supported()) { toast(window.isSecureContext ? "This browser has no speech recognition. Use Chrome, Edge or Safari." : "The microphone needs the https address (or 127.0.0.1)."); return; }
    this.stop(this.pane);
    const rec = new this.SR(); rec.continuous = true; rec.interimResults = true; rec.lang = navigator.language || "en-US";
    const base = p.input.value ? p.input.value.replace(/\s*$/, " ") : ""; let final = "";
    rec.onresult = e => {
      let interim = "";
      for (let i = e.resultIndex; i < e.results.length; i++) { const t = e.results[i][0].transcript; if (e.results[i].isFinal) final += t; else interim += t; }
      p.input.value = base + final + interim; p.showSuggestion();
    };
    rec.onerror = e => { if (e.error === "not-allowed" || e.error === "service-not-allowed") toast("Microphone access was blocked. Allow it in the browser's site settings."); else if (e.error !== "no-speech" && e.error !== "aborted") toast("Dictation stopped: " + e.error); };
    rec.onend = () => { if (this.rec === rec) { this.rec = null; this.pane = null; p.el.querySelector(".cmic").classList.remove("rec"); } };
    try { rec.start(); } catch (e) { toast("Could not start the microphone."); return; }
    this.rec = rec; this.pane = p; p.el.querySelector(".cmic").classList.add("rec"); p.input.focus();
  },
  stop(p) { if (this.rec && (!p || this.pane === p)) { const r = this.rec; this.rec = null; if (this.pane) this.pane.el.querySelector(".cmic").classList.remove("rec"); this.pane = null; try { r.stop(); } catch (e) {} } },
};

const panes = []; let activePane = null;
function savePanes() {
  try { localStorage.setItem("jv-panes", JSON.stringify(panes.map(p => ({ agentId: p.agentId, sid: p.sid, model: p.modelSel.value, effort: p.effortSel.value })))); localStorage.setItem("jv-pane-active", String(panes.indexOf(activePane))); } catch (e) {}
}

class Pane {
  constructor(state = {}) {
    this.agentId = state.agentId || null; this.sid = state.sid || null;
    this.turn = 0; this.since = 0; this.timer = null; this.live = null; this.buf = ""; this.tools = [];
    const el = document.createElement("section"); el.className = "pane";
    el.innerHTML = `<div class="panehead"><span class="dot"></span><span class="ptitle">New agent</span><span class="pmodel muted"></span><button class="btn ghost small pstop" hidden>Stop</button><button class="iconbtn pclose" aria-label="Close this pane" title="Close this pane (the agent keeps working)">✕</button></div>
      <div class="chatlog"></div>
      <form class="chatform"><div class="composer">
        <button type="button" class="sugg" hidden><kbd>Tab</kbd><span></span></button>
        <textarea class="chatin" rows="2" placeholder="Reply to JARVIS…"></textarea>
        <div class="ctools"><button type="button" class="iconbtn cmic" aria-label="Dictate" title="Dictate">${MIC_SVG}</button><select class="cmodel" aria-label="Model" title="Model for this agent's next message"></select><select class="cmodel ceffort" aria-label="Effort" title="How hard the model thinks on the next message. Higher is slower and uses more of the plan."></select><span class="cspacer"></span><button class="btn csend" aria-label="Send" title="Send (Enter)">↑</button></div>
      </div></form>`;
    this.el = el; this.log = el.querySelector(".chatlog"); this.input = el.querySelector(".chatin"); this.sendBtn = el.querySelector(".csend");
    this.suggestion = ""; this.suggBtn = el.querySelector(".sugg"); this.modelSel = el.querySelector(".cmodel");
    fillModels(this.modelSel, state.model);
    this.effortSel = el.querySelector(".ceffort"); fillEfforts(this.effortSel, state.effort);
    this.effortSel.onchange = () => { try { localStorage.setItem("jv-effort", this.effortSel.value); } catch (e) {} savePanes(); };
    this.modelSel.onchange = () => {
      try { localStorage.setItem("jv-model", this.modelSel.value); } catch (e) {}
      const to = providerOf(this.modelSel.value);
      if (this.sid && this.lastProvider && to !== this.lastProvider) toast(`${modelLabel(this.modelSel.value) || "Claude"} will pick up this chat from its saved text. It cannot see the other model's tool output, so it may re-check files.`);
      savePanes();
    };
    el.addEventListener("pointerdown", () => setActive(this));
    el.querySelector(".pclose").onclick = e => { e.stopPropagation(); closePane(this); };
    el.querySelector(".pstop").onclick = e => { e.stopPropagation(); this.stop(); };
    el.querySelector(".cmic").onclick = () => Dictation.toggle(this);
    this.suggBtn.onclick = () => this.acceptSuggestion();
    this.input.addEventListener("keydown", e => {
      if (e.key === "Tab" && !e.shiftKey && this.canSuggest()) { e.preventDefault(); this.acceptSuggestion(); return; }
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); el.querySelector("form").requestSubmit(); }
    });
    this.input.addEventListener("input", () => { this.showSuggestion(); this.fit(); this.warm(); });
    this.input.addEventListener("focus", () => this.warm());
    el.querySelector("form").onsubmit = e => { e.preventDefault(); Dictation.stop(this); this.send(); };
  }
  /* The likely next message: Tab (or a tap on the chip) puts it in the box. */
  canSuggest() { const v = this.input.value; return !!this.suggestion && v !== this.suggestion && (!v.trim() || this.suggestion.toLowerCase().startsWith(v.toLowerCase())); }
  setSuggestion(s) { this.suggestion = s || ""; this.showSuggestion(); }
  showSuggestion() {
    const on = this.canSuggest(); this.suggBtn.hidden = !on;
    if (on) this.suggBtn.querySelector("span").textContent = this.suggestion;
    this.input.placeholder = this.suggestion && !this.input.value ? this.suggestion : "Reply to JARVIS…";
  }
  acceptSuggestion() { if (!this.suggestion) return; this.input.value = this.suggestion; this.showSuggestion(); this.input.focus(); this.input.setSelectionRange(this.input.value.length, this.input.value.length); }
  showModel(used) { const el = this.el.querySelector(".pmodel"); el.textContent = used ? modelLabel(used) : ""; el.title = used ? "Model that answered: " + used : ""; }
  add(cls, html) { const d = document.createElement("div"); d.className = "msg " + cls; d.innerHTML = html; this.log.appendChild(d); this.toBottom(true); return d; }
  /* Follow the reply only while the reader is at the bottom: scrolling up to
     re-read is not yanked back down by every new word. */
  atBottom() { const l = this.log; return l.scrollHeight - l.scrollTop - l.clientHeight < 80; }
  toBottom(force) { if (force || this.stick) this.log.scrollTop = this.log.scrollHeight; }
  /* Open Claude ahead of the message (about 4 s of start-up), once per minute. */
  warm() {
    if (providerOf(this.modelSel.value) !== "claude" || (this.sid && !this.agentId)) return;
    const key = [this.agentId, this.modelSel.value, this.effortSel.value].join("|");
    if (this.warmed === key && Date.now() - this.warmedAt < 60000) return;
    this.warmed = key; this.warmedAt = Date.now();
    post("/api/agents/warm", { agent_id: this.agentId, model: this.modelSel.value, effort: this.effortSel.value }).catch(() => {});
  }
  /* Text arrives in bursts; reveal it at an even pace that speeds up when it
     falls behind, so a reply flows the way Claude's does. */
  reveal() {
    if (this.raf) return;
    const step = () => {
      this.raf = null; if (!this.live) return;
      const target = this.target || "", gap = target.length - this.shown;
      if (gap > 0) this.shown += Math.max(3, Math.ceil(gap / 10));
      if (this.shown > target.length) this.shown = target.length;
      const body = target.slice(0, this.shown);
      this.live.innerHTML = this.liveHead + (body ? md(body) : this.waitLine) + (this.working && body ? `<span class="caret"></span>` : "");
      this.toBottom();
      if (this.shown < target.length) this.raf = requestAnimationFrame(step);
    };
    this.raf = requestAnimationFrame(step);
  }
  paint(s) {
    this.stick = this.atBottom();
    this.working = s.status === "working";
    this.liveHead = whoTag(modelLabel(s.model) || modelLabel(s.model_used)) + toolLine(this.tools);
    this.waitLine = this.working ? `<span class="thinking">${this.tools.length ? "Working" : "Thinking"}</span>` : "<span class='tool'>(no reply)</span>";
    this.target = stripSuggest(this.buf);
    if (!this.working) this.shown = Math.max(this.shown, this.target.length - 400);
    this.reveal();
  }
  setHead(title, status) {
    if (title) this.el.querySelector(".ptitle").textContent = title.slice(0, 60);
    const dot = this.el.querySelector(".dot"); dot.className = "dot " + (status || ""); dot.title = STATUS[status] || "";
    this.el.querySelector(".pstop").hidden = status !== "working";
    this.sendBtn.disabled = status === "working";
  }
  welcome() {
    this.halt(); this.agentId = null; this.sid = null; this.log.innerHTML = ""; this.setHead("New agent", ""); this.setSuggestion(""); this.showModel("");
    const d = this.add("ai", `Ask anything, or ask me to <strong>build or change this app</strong>. I can read JARVIS's data, run analyses and backtests, search the web, and edit the code. I cannot place or cancel real-money orders.<div class="suggest">${SUGGEST.map(s => `<button type="button">${esc(s)}</button>`).join("")}</div><div class="tool">Each agent works on its own. Open ✦ Agents to see them all, or put two side by side.</div>`);
    d.querySelectorAll(".suggest button").forEach(b => b.onclick = () => { this.input.value = b.textContent; this.input.focus(); });
    savePanes();
  }
  halt() { clearTimeout(this.timer); this.timer = null; this.live = null; this.polling = false; if (this.raf) cancelAnimationFrame(this.raf); this.raf = null; }
  async open({ agentId = null, sid = null } = {}) {
    this.halt(); this.agentId = agentId; this.sid = sid; this.log.innerHTML = ""; this.setSuggestion(""); this.showModel(""); let title = null, state = null;
    if (agentId) { try { state = await api("/api/agents/" + encodeURIComponent(agentId)); } catch (e) {} if (!state || state.error) { state = null; this.agentId = null; } }
    if (state && state.session_id) this.sid = state.session_id;
    if (this.sid) {
      try {
        const c = await api("/api/chats/" + encodeURIComponent(this.sid)); title = c.title;
        (c.messages || []).forEach(m => m.role === "user" ? this.add("me", esc(m.text)) : this.add("ai", whoTag(m.model) + toolLine(m.tools || []) + md(stripSuggest(m.text || ""))));
        const lastAi = [...(c.messages || [])].reverse().find(m => m.role === "assistant");
        this.lastProvider = lastAi ? (/^GPT/i.test(lastAi.model || "") ? "codex" : "claude") : null;
      } catch (e) { if (!state) { this.welcome(); return; } }
    }
    if (state) {
      title = state.title || title; this.showModel(state.model_used);
      if (state.status !== "working") this.setSuggestion(state.suggestion);
      if (state.model != null && MODELS.some(m => m.id === state.model)) this.modelSel.value = state.model;
      if (state.effort != null && EFFORTS.some(([id]) => id === state.effort)) this.effortSel.value = state.effort;
      // A running turn is not in the saved history yet; a finished one is,
      // unless it never got a session id (then show it from the agent).
      if (state.status === "working" || !this.sid) this.follow(state);
    }
    if (!this.sid && !state) { this.welcome(); return; }
    this.setHead(title || "Chat", state ? state.status : "idle"); savePanes();
  }
  follow(state, shown) {
    this.turn = state.turn; this.since = 0; this.buf = ""; this.tools = []; this.target = ""; this.shown = 0; this.stick = true;
    if (!shown) { this.add("me", esc(state.message || "")); this.live = this.add("ai", `<span class="thinking">Thinking</span>`); }
    this.poll();
  }
  async send() {
    const text = this.input.value.trim(); if (!text || this.working || this.sendBtn.disabled) return;
    if (this.log.querySelector(".suggest")) this.log.innerHTML = "";
    // Show the message and a thinking line at once, before the server answers.
    this.halt(); this.sendBtn.disabled = true; this.setSuggestion("");
    this.input.value = ""; this.fit();
    const mine = this.add("me", esc(text)), live = this.add("ai", `<span class="thinking">Thinking</span>`);
    this.setHead(this.sid ? null : text, "working");
    let r;
    try { r = await (await post("/api/agents/send", { message: text, agent_id: this.agentId, session_id: this.sid, model: this.modelSel.value, effort: this.effortSel.value })).json(); }
    catch (e) { r = { error: e.message }; }
    if (r.error) {
      live.innerHTML = `<div class="err">${esc(r.error)}</div>`;
      if (!this.input.value) { this.input.value = text; this.fit(); }
      mine.classList.add("unsent"); this.setHead(null, r.agent ? r.agent.status : "idle");
      this.sendBtn.disabled = !!(r.agent && r.agent.status === "working"); return;
    }
    this.agentId = r.agent.id; if (r.agent.session_id) this.sid = r.agent.session_id;
    savePanes(); refreshAgentCount();
    this.live = live; this.follow(r.agent, true);
  }
  fit() { const t = this.input; t.style.height = "auto"; t.style.height = Math.min(t.scrollHeight, innerHeight * 0.4) + "px"; }
  /* Long-poll: the server holds the request until new text arrives (or 15 s
     pass), so words show as they stream with no fixed polling delay. */
  async poll() {
    if (!this.agentId || this.polling) return;
    this.polling = true;
    const id = this.agentId;
    let s;
    try { s = await api(`/api/agents/${encodeURIComponent(id)}?since=${this.since}&turn=${this.turn}&wait=15`); }
    catch (e) { this.polling = false; if (this.agentId === id) this.timer = setTimeout(() => this.poll(), 1500); return; }
    this.polling = false;
    if (this.agentId !== id) return;
    if (s.error) { this.setHead(null, "error"); if (this.live) this.live.innerHTML += `<div class="err">The server no longer has this agent (it restarted). The saved chat is in History.</div>`; this.halt(); return; }
    if (s.turn !== this.turn) { this.turn = s.turn; this.since = 0; this.buf = ""; this.tools = []; }
    for (const ev of s.events) {
      if (ev.type === "text") this.buf += ev.text;
      else if (ev.type === "tool") this.tools.push(ev.name);
      else if (ev.type === "error") this.buf += "\n\n**" + ev.text + "**";
    }
    this.since = s.next;
    if (s.session_id && s.session_id !== this.sid) { this.sid = s.session_id; savePanes(); }
    if (s.provider) this.lastProvider = s.provider;
    if (this.live) this.paint(s);
    this.setHead(s.title, s.status); this.showModel(s.model_used);
    if (s.status === "working") this.timer = setTimeout(() => this.poll(), 0);
    else { this.timer = null; this.setSuggestion(s.suggestion); refreshAgentCount(); refreshUsage(); if (!$("chatagents").hidden) renderAgents(); }
  }
  async stop() { if (this.agentId) { await post("/api/agents/stop", { agent_id: this.agentId }); toast("Stopping…"); } }
}

function setActive(p) {
  activePane = p; panes.forEach(x => x.el.classList.toggle("active", x === p));
  $("panes").classList.toggle("two", panes.length > 1); $("paneswap").hidden = panes.length < 2; savePanes();
}
function addPane(state) {
  const p = new Pane(state); panes.push(p); $("panes").appendChild(p.el);
  if (panes.length > 1 && !$("chat").hidden && $("chat").offsetWidth < 760 && innerWidth > 860) setChatWidth(Math.min(innerWidth - 60, 960));
  setActive(p); return p;
}
function closePane(p) {
  if (panes.length < 2) { p.welcome(); return; }
  p.halt(); p.el.remove(); panes.splice(panes.indexOf(p), 1); setActive(panes[0]);
}
function ensurePane() { if (!panes.length) addPane().welcome(); return activePane || panes[0]; }
/* Open an agent or a saved chat: in the active pane, or beside it. A target
   already open in a pane is focused rather than opened twice. */
function openTarget(target, beside = false) {
  const shown = panes.find(p => (target.agentId && p.agentId === target.agentId) || (target.sid && p.sid === target.sid));
  if (shown) { setActive(shown); openChat(); return; }
  let p;
  if (beside) p = panes.length < 2 ? addPane() : panes.find(x => x !== activePane);
  else p = ensurePane();
  setActive(p); openChat();
  if (target.agentId || target.sid) p.open(target); else p.welcome();
  $("chathist").hidden = true; $("chatagents").hidden = true;
}

function chatInput() { return ensurePane().input; }
function openChat() { $("chat").hidden = false; ensurePane(); applyChatWidth(); refreshAgentCount(); refreshUsage(false); setTimeout(() => chatInput().focus(), 50); }
function newChat() { const p = ensurePane(); p.welcome(); $("chathist").hidden = true; $("chatagents").hidden = true; openChat(); }
function loadChat(id) { openTarget({ sid: id }); }
$("chatbtn").onclick = openChat; $("chatclose").onclick = () => $("chat").hidden = true;
$("chatnew").onclick = newChat; $("chatsnew").onclick = newChat;
$("paneswap").onclick = () => setActive(panes.find(p => p !== activePane) || activePane);

/* ---- panel width: drag the left edge; double-click it to reset */
const CHAT_MIN = 340, CHAT_DEFAULT = 470;
function setChatWidth(w, save = true) {
  w = Math.round(Math.max(CHAT_MIN, Math.min(w, innerWidth - 40)));
  $("chat").style.width = w + "px"; if (save) try { localStorage.setItem("jv-chat-w", String(w)); } catch (e) {}
}
function applyChatWidth() {
  if (innerWidth <= 860) { $("chat").style.width = ""; return; }
  let w = CHAT_DEFAULT; try { w = +localStorage.getItem("jv-chat-w") || CHAT_DEFAULT; } catch (e) {}
  if (panes.length > 1 && w < 760) w = Math.min(innerWidth - 60, 960);
  setChatWidth(w, false);
}
$("chatgrip").addEventListener("pointerdown", e => {
  if (innerWidth <= 860) return;
  e.preventDefault(); const grip = e.currentTarget; grip.setPointerCapture(e.pointerId); grip.classList.add("drag"); document.body.classList.add("resizing");
  const move = ev => setChatWidth(innerWidth - ev.clientX, false);
  const up = ev => { grip.releasePointerCapture(ev.pointerId); grip.classList.remove("drag"); document.body.classList.remove("resizing"); setChatWidth($("chat").offsetWidth); grip.removeEventListener("pointermove", move); grip.removeEventListener("pointerup", up); };
  grip.addEventListener("pointermove", move); grip.addEventListener("pointerup", up);
});
$("chatgrip").ondblclick = () => setChatWidth(panes.length > 1 ? Math.min(innerWidth - 60, 960) : CHAT_DEFAULT);
$("chatgrip").addEventListener("keydown", e => { if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); setChatWidth($("chat").offsetWidth + (e.key === "ArrowLeft" ? 40 : -40)); } });
$("chatgrip").tabIndex = 0;
$("chatwide").onclick = () => setChatWidth($("chat").offsetWidth < innerWidth * 0.75 ? innerWidth - 60 : (panes.length > 1 ? 960 : CHAT_DEFAULT));
addEventListener("resize", () => { if (!$("chat").hidden) applyChatWidth(); });

/* ---- agents list */
async function refreshAgentCount() {
  try { const a = await api("/api/agents"); const b = $("agentcount"); b.hidden = !a.working; b.textContent = a.working; return a; } catch (e) { return null; }
}
async function renderAgents() {
  const a = await refreshAgentCount(); if (!a) { $("agentlist").innerHTML = `<div class="err">Could not load agents.</div>`; return; }
  $("agentsnote").textContent = `${a.working} working · up to ${a.max_parallel} at once on this PC`;
  $("agentlist").innerHTML = a.agents.map(g => `<div class="arow" data-id="${esc(g.id)}">
      <span class="dot ${esc(g.status)}" title="${esc(STATUS[g.status] || g.status)}"></span>
      <div class="ainfo"><div class="t">${esc(g.title)}</div>
        <div class="m">${esc(STATUS[g.status] || g.status)} · ${when(g.updated)}${g.tool_count ? ` · ${g.tool_count} tool${g.tool_count === 1 ? "" : "s"}` : ""}${panes.some(p => p.agentId === g.id) ? " · open" : ""}</div>
        ${g.preview ? `<div class="p">${esc(g.preview)}</div>` : ""}</div>
      <div class="abtns"><button class="btn ghost small" data-act="open">Open</button><button class="btn ghost small" data-act="beside">Beside</button>${g.status === "working" ? `<button class="btn ghost small" data-act="stop">Stop</button>` : `<button class="iconbtn" data-act="dismiss" title="Remove from this list (the chat stays in History)" aria-label="Remove">✕</button>`}</div></div>`).join("")
    || `<div class="muted small">No agents yet. Send a message to start one; press <b>+ New agent beside</b> to run a second at the same time.</div>`;
  $("agentlist").querySelectorAll(".arow").forEach(row => row.querySelectorAll("[data-act]").forEach(b => b.onclick = async () => {
    const id = row.dataset.id, act = b.dataset.act;
    if (act === "open") openTarget({ agentId: id });
    else if (act === "beside") openTarget({ agentId: id }, true);
    else if (act === "stop") { await post("/api/agents/stop", { agent_id: id }); setTimeout(renderAgents, 600); }
    else if (act === "dismiss") { await post("/api/agents/dismiss", { agent_id: id }); renderAgents(); }
  }));
}
$("chatagentsbtn").onclick = () => { const g = $("chatagents"); g.hidden = !g.hidden; $("chathist").hidden = true; if (!g.hidden) renderAgents(); };
$("agentbeside").onclick = () => { openTarget({}, true); chatInput().focus(); };
setInterval(() => { if (!$("chat").hidden) { if (!$("chatagents").hidden) renderAgents(); else refreshAgentCount(); } }, 4000);

/* ---- history */
async function renderHistory(q = "") {
  try {
    const list = (await api("/api/chats?q=" + encodeURIComponent(q))).chats || [];
    $("chathistlist").innerHTML = list.map(c => `<div class="hitem" data-id="${esc(c.id)}"><div class="t">${esc(c.title)}</div><div class="m">${when(c.updated)} · ${c.turns} message${c.turns === 1 ? "" : "s"}</div></div>`).join("") || `<div class="muted small">No saved chats yet.</div>`;
    $("chathistlist").querySelectorAll(".hitem").forEach(el => el.onclick = () => loadChat(el.dataset.id));
  } catch (e) {}
}
$("chathistbtn").onclick = () => { const h = $("chathist"); h.hidden = !h.hidden; $("chatagents").hidden = true; if (!h.hidden) { renderHistory($("chathistq").value); $("chathistq").focus(); } };
$("chathistq").oninput = e => renderHistory(e.target.value);
async function renderChatsView() {
  const q = $("chatsearch").value;
  const list = (await api("/api/chats?q=" + encodeURIComponent(q))).chats || [];
  $("chatlist").innerHTML = list.map(c => `<div class="ccard" data-id="${esc(c.id)}"><div class="t">${esc(c.title)}</div><div class="p">${esc(c.preview || "")}</div>
    <div class="m"><span>${when(c.updated)} · ${c.turns} message${c.turns === 1 ? "" : "s"}</span><button class="btn ghost small" data-del="${esc(c.id)}">Delete</button></div></div>`).join("") || `<div class="card muted">No saved chats yet. Start one with ✦ New chat.</div>`;
  $("chatlist").querySelectorAll(".ccard").forEach(el => el.onclick = e => { if (e.target.dataset.del) return; loadChat(el.dataset.id); });
  $("chatlist").querySelectorAll("[data-del]").forEach(b => b.onclick = async e => { e.stopPropagation(); if (!confirm("Delete this chat from your history?")) return; await post("/api/chats/delete", { id: b.dataset.del }); panes.filter(p => p.sid === b.dataset.del).forEach(p => p.welcome()); renderChatsView(); });
}
$("chatsearch").oninput = () => renderChatsView();

/* ---- restore the panes from the last visit */
function restorePanes() {
  let saved = [], active = 0;
  try { saved = JSON.parse(localStorage.getItem("jv-panes") || "[]"); active = +localStorage.getItem("jv-pane-active") || 0; } catch (e) {}
  if (!saved.length) { let old = null; try { old = localStorage.getItem("jv-chat-sid"); } catch (e) {} saved = [{ sid: old }]; }
  saved.slice(0, 2).forEach(s => { const p = addPane({ model: s.model }); if (s.agentId || s.sid) p.open(s); else p.welcome(); });
  setActive(panes[Math.min(active, panes.length - 1)] || panes[0]);
}

/* ------------------------------------------------------------ refresh loop */
const last = {};
const due = (k, ms, force) => { if (force || !last[k] || Date.now() - last[k] > ms) { last[k] = Date.now(); return true; } return false; };
async function safe(fn) { try { await fn(); setLive(true); } catch (e) { console.warn(e); } }
/* System health: shown only when a scheduled job is overdue or failing. A
   healthy web server does not mean healthy trading, so this reads the jobs'
   own heartbeats (data/paper/heartbeats), not the server's. */
const JOB_NAMES = { paper_trade: "APEX trading", paper_trade_ai: "AI-basket trading", paper_snapshot: "5-min snapshot", real_recorder: "real-money recorder", paper_review: "weekly review" };
async function loadHealth() {
  const el = $("healthbar");
  const show = ["controls", "paper", "overview", "real", "markets"].includes(view);
  if (!show) { el.hidden = true; return; }
  let d;
  try { d = await api("/api/health"); } catch { d = null; }
  if (!Array.isArray(d?.readiness)) {
    el.hidden = false;
    el.className = "verdict warn";
    el.textContent = "Monitoring status unavailable. Check the server version and connection.";
    if (!d || d.error) return;
  }
  if (!["controls", "paper"].includes(view)) {
    if (!Array.isArray(d.readiness)) return;
    el.hidden = !d.readiness.length;
    el.className = "verdict warn";
    el.textContent = d.readiness.length ? d.readiness[0] + " Details in Controls." : "";
    return;
  }
  const bad = (d.jobs || []).filter(j => j.overdue || j.failing);
  const exc = [...(d.exceptions || []), ...(Array.isArray(d.readiness) ? d.readiness : []).map(text => ({level: "warn", text}))];
  const warn = exc.filter(e => e.level === "warn"), info = exc.filter(e => e.level !== "warn");
  if (!bad.length && !exc.length && Array.isArray(d.readiness)) { el.hidden = true; return; }
  if (!Array.isArray(d.readiness)) warn.push({text: "Monitoring status unavailable. Check the server version."});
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
  if (due("health", 60000, force)) safe(loadHealth); else if (force && !["controls", "paper"].includes(view)) $("healthbar").hidden = true;
  if (view === "overview") {
    if (!ovCharts.SPY) buildOverview();
    if (open && due("ovq", live, force)) safe(async () => { const q = (await api("/api/quotes?symbols=SPY,QQQ,IWM")).quotes; OV.forEach(o => q[o.s] && ovCharts[o.s].rng === "1D" && ovCharts[o.s].live(q[o.s].price)); });
    if (due("sectors", 30000, force)) safe(async () => { sectorData = await api("/api/sectors"); renderHeat(); });
    if (due("market", 300000, force && !marketData)) safe(async () => { marketData = await api("/api/market"); renderMovers(); });
    if (due("macro", 3600000, force && !macroData)) safe(async () => { macroData = await api("/api/macro"); renderOvKpis(); });
    if (due("mnews", 300000, force && !mnews)) safe(async () => { mnews = await api("/api/news/market"); renderOvKpis(); $("ovnews").innerHTML = (mnews.items || []).slice(0, 8).map(newsItem).join(""); });
    if (due("realk", 4500, force)) safe(async () => { realData = await api("/api/real"); renderBooks(); });
    if (due("realh", 120000, force)) safe(async () => { realHist = await api("/api/real/history?range=1M&broker=all"); renderBooks(); });
    if (due("paperk", 15000, force)) safe(async () => { paperData = await api("/api/state"); renderBooks(); });
    if (due("map", 300000, force && !mapData)) safe(loadMap); else if (force) renderOvFlow();
  } else if (view === "markets") {
    if (due("mlive", live, force)) safe(async () => { mktLive = await api("/api/quotes?symbols=SPY,QQQ,IWM"); renderMLive(open); }); else renderMLive(open);
    if (due("market", 300000, force))safe(async () => { marketData = await api("/api/market"); renderMarkets(); });
    if (due("macro", 1800000, force && !macroData)) safe(async () => { macroData = await api("/api/macro"); renderMacro(); renderMarkets(); });
    renderMacro(); renderMarkets();
  } else if (view === "news") {
    renderNews();
    if (newsMode === "market" && due("mnews", 300000, force && !mnews)) safe(async () => { mnews = await api("/api/news/market"); renderNews(); });
    if (newsMode === "holdings" && due("hnews", 900000, force && !hnews)) safe(async () => { hnews = await api("/api/news"); renderNews(); });
  } else if (view === "real") { if (due("sma", 600000, force)) safe(loadSma); if (due("tax", 1800000, force)) safe(loadTax); if (due("real", 4500, force)) safe(async () => { realData = await api("/api/real"); renderReal(); }); if (due("pnl", 60000, force)) safe(loadPnl); }
  else if (view === "paper") {
    if (due("paper", 5000, force)) safe(async () => {
      const requested = paperSleeve;
      let result;
      try { result = await api("/api/state?sleeve=" + requested); }
      catch { result = null; }
      if (paperSleeve !== requested) return;
      paperView = result?.sleeve === requested ? result : {error: "Unavailable"};
      renderPaper();
    });
    if (due("timing", 60000, force)) safe(loadTiming);
    if (due("signalPerformance", 60000, force)) safe(loadSignals);
    if (due("cmp", 60000, force)) safe(loadCompare);
  }
  else if (view === "research") { if (due("research", 60000, force)) safe(loadResearch); }
  else if (view === "map") { if (due("map", 300000, force && !mapData)) safe(loadMap); else if (force) renderMap(); }
  else if (view === "controls") { if (due("controls", 15000, force)) safe(loadControls); }
  else if (view === "chats") { if (force) safe(renderChatsView); }
  else if (view === "symbol") {
    if (force) safe(loadSymbol);
    else if (open && symChart && symChart.rng === "1D" && due("symq", live)) safe(async () => { const q = (await api("/api/quotes?symbols=" + symbol)).quotes[symbol]; if (q) symChart.live(q.price); });
  }
  if (!document.querySelector(".tape").hidden && due("tape", live, force && !lastQuotes.SPY)) tickTape();  // the tape is hidden by default: a calmer page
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
  restorePanes();
  setInterval(() => refresh(false), 5000);
})();

/* ------------------------------------------------------------ company logos
   Decorates every ticker cell (APEX list, holdings, screener, movers, earnings)
   with the company logo from /api/logo (server-cached). A missing logo (404)
   removes the <img>, leaving the plain ticker or the coloured initials badge. */
(() => {
  const SKIP = new Set(["SPY", "QQQ", "IWM", "DIA"]);
  const mk = (sym, cls) => {
    const im = new Image();
    im.className = cls; im.alt = ""; im.loading = "lazy"; im.decoding = "async";
    im.onerror = () => im.remove();
    im.src = "/api/logo?symbol=" + encodeURIComponent(sym);
    return im;
  };
  let queued = false;
  function decorate() {
    queued = false;
    document.querySelectorAll("td.sym[data-sym]:not([data-lg])").forEach(td => {
      td.dataset.lg = "1";
      const sym = td.dataset.sym;
      if (!sym || SKIP.has(sym) || td.querySelector(".poscell")) return;
      td.prepend(mk(sym, "lgimg"));
    });
    document.querySelectorAll(".symbadge:not([data-lg])").forEach(b => {
      b.dataset.lg = "1";
      const td = b.closest("[data-sym]");
      if (td && td.dataset.sym) b.append(mk(td.dataset.sym, "lgbadge"));
    });
  }
  new MutationObserver(() => { if (!queued) { queued = true; requestAnimationFrame(decorate); } })
    .observe(document.body, { childList: true, subtree: true });
  decorate();
})();
