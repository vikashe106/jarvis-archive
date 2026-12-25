"""Live dashboard: the paper book and the operator's REAL accounts, read-only, local.

    .\\.venv\\Scripts\\python.exe scripts\\paper_live.py      then open http://127.0.0.1:8765

The static dashboard.html is a snapshot, so reloading it can only ever show the
last snapshot. This serves the same book live: account, positions marked at
live Webull quotes, P&L in dollars and in R, open orders, timing coverage, and an
equity curve that grows while the page is open.

**Read-only by construction.** It calls `portfolio()`, `open_order_legs()` and
market-data snapshots, and nothing else -- there is no route, button or code
path here that can place or cancel an order.

**Bound to 127.0.0.1.** Other machines on the network cannot reach it.

**One refresh per 5 seconds, however many tabs.** A lock and a cache sit in
front of Webull, so ten open tabs cost the same API calls as one: about a dozen
calls a minute, well inside the 300/minute market-data limit the scheduler's
price feed also shares.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import importlib.util
import json
import os
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))

REFRESH_SECONDS = 5


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / f"scripts/{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LiveBook:
    """Caches one read of the account + quotes for REFRESH_SECONDS."""

    def __init__(self, args) -> None:
        from dotenv import load_dotenv

        if args.env_file:
            load_dotenv(args.env_file, override=False)
        from jarvis.config import Settings
        from jarvis.providers.broker.alpaca_paper import SLEEVE_KEYS, AlpacaPaperBroker

        self.args = args
        self.settings = Settings()
        self.runner = _load("run_paper_apex")
        import web_features as _wf

        self.web = _wf
        self.snapshot = _load("paper_snapshot")
        # The paper book is the two Alpaca paper accounts of the catalyst timing
        # experiment (H-e993e7f5df): "alert" and "control", each its own account
        # and its own state folder under data/paper/catalyst, exactly where
        # scripts/run_paper_catalyst.py keeps them. Webull is retired; its
        # history stays on disk. Each account is verified as paper (fails
        # closed); one that cannot be verified is simply not offered.
        self.root = args.data_root / "paper" / "catalyst"
        self.sleeves: dict[str, tuple] = {}
        self.sleeve_errors: dict[str, str] = {}
        for name in SLEEVE_KEYS:
            try:
                self.sleeves[name] = (AlpacaPaperBroker.from_settings(self.settings, name),
                                      self.root / name)
            except Exception as exc:
                self.sleeve_errors[name] = f"{type(exc).__name__}: {exc}"
                print(f"paper sleeve {name} unavailable: {self.sleeve_errors[name]}", flush=True)
        self.default_sleeve = next(iter(self.sleeves), "alert")
        self.broker = self.sleeves[self.default_sleeve][0] if self.sleeves else None
        self._recorded: dict[str, float] = {}
        self._sleeve_state: dict[str, tuple[float, dict]] = {}
        self._lock = threading.Lock()
        self._state: dict | None = None
        self._at = 0.0
        self._real_lock = threading.Lock()
        self._real: dict | None = None
        self._real_at = 0.0
        self._rh: list | None = None
        self._rh_at = 0.0
        self._rh_err = ""
        self._q_lock = threading.Lock()
        self._q: dict = {}
        self._q_at: dict[str, float] = {}
        self._fid: list | None = None
        self._fid_key: tuple | None = None
        self.fidelity_dirs = [Path.home() / "Downloads", args.data_root / "real"]
        from jarvis.providers.free_stack import from_settings as _free_stack

        self.free_stack = _free_stack(self.settings, args.data_root / "cache/free_stack")

    # -- live quotes (Robinhood, read-only) ---------------------------------
    # Webull is retired (its market-data key now answers IP_NOT_ALLOWED), so the
    # web app prices everything from Robinhood's quote tool. The client is built
    # with allow_writes=False: a write tool raises before it reaches the network.

    QUOTE_TTL = 4.0  # seconds a cached quote is reused across views and the tape

    def quotes(self, symbols) -> dict:
        from jarvis.providers.broker.adapter import RobinhoodBroker
        from jarvis.providers.broker.mcp_client import RobinhoodMcpClient
        from jarvis.providers.broker.oauth import RobinhoodOAuthClient

        syms = sorted({str(s).upper() for s in symbols if s})
        now = time.monotonic()
        with self._q_lock:
            need = [s for s in syms if now - self._q_at.get(s, -1e9) >= self.QUOTE_TTL]
            if need:
                try:
                    with RobinhoodMcpClient(RobinhoodOAuthClient(), allow_writes=False) as client:
                        # Quotes are not account-specific; the adapter only needs a label.
                        rb = RobinhoodBroker(client, "quotes-only")
                        for i in range(0, len(need), 50):
                            self._q.update(rb.get_quotes(need[i:i + 50]))
                    for s in need:
                        self._q_at[s] = now
                except Exception as exc:  # serve what is cached; never guess a price
                    print(f"robinhood quotes failed: {type(exc).__name__}: {str(exc)[:160]}", flush=True)
            return {s: self._q[s] for s in syms if s in self._q}

    # -- real money (read-only) --------------------------------------------

    ROBINHOOD_EVERY = 30   # seconds between Robinhood account reads (positions, cash)
    REAL_QUOTES_EVERY = 5  # seconds between price updates of those positions

    def cached_real_state(self) -> dict:
        """Return the last snapshot without starting an account refresh."""
        return dict(self._real or {})

    def real_state(self) -> dict:
        with self._real_lock:
            now = time.monotonic()
            if self._real is not None and now - self._real_at < self.REAL_QUOTES_EVERY:
                return self._real
            try:
                self._real = self._read_real(now)
            except Exception as exc:
                stale = dict(self._real or {})
                stale["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                self._real = stale
            self._real_at = now
            return self._real

    def _read_real(self, now: float) -> dict:
        from jarvis.apex.real_book import (
            find_fidelity_csv,
            parse_fidelity_csv,
            read_robinhood,
        )

        notes = []
        if self._rh is None or now - self._rh_at >= self.ROBINHOOD_EVERY:
            try:
                self._rh = read_robinhood()
                self._rh_err = ""
            except Exception as exc:
                self._rh_err = (f"Robinhood unreachable ({type(exc).__name__}); "
                                "run: .\\jarvis.cmd broker authorize")
            self._rh_at = now
        if self._rh_err:
            notes.append(self._rh_err)

        fid_path = find_fidelity_csv(self.fidelity_dirs)
        fid = []
        if fid_path is not None:
            mtime = fid_path.stat().st_mtime
            if self._fid_key != (str(fid_path), mtime):
                as_of = dt.datetime.fromtimestamp(mtime, dt.UTC).isoformat(timespec="seconds")
                text = fid_path.read_text(encoding="utf-8-sig", errors="replace")
                self._fid = parse_fidelity_csv(text, as_of)
                self._fid_key = (str(fid_path), mtime)
            fid = self._fid or []
        else:
            notes.append("No Fidelity export found: on Fidelity, Positions -> Download, "
                         "and leave the Portfolio_Positions_*.csv in Downloads.")

        hidden = set(self.web.real_settings().get("hidden", []))
        accounts = [a for a in (self._rh or []) + fid if f"{a.broker} {a.number}" not in hidden]
        symbols = sorted({h.symbol for a in accounts for h in a.holdings})
        quotes = {}
        if symbols:
            quotes = self.quotes(symbols)
        out, total, unreal, day = [], 0.0, 0.0, 0.0
        for a in accounts:
            rows, value = [], a.cash
            for h in a.holdings:
                q = quotes.get(h.symbol)
                price = float(q.effective_price) if q and q.effective_price else h.last_price
                prev = float(q.previous_close) if q and q.previous_close else None
                mv = h.quantity * price if price is not None else None
                pnl = h.quantity * (price - h.avg_cost) if price is not None and h.avg_cost else None
                dchg = h.quantity * (price - prev) if price is not None and prev else None
                rows.append({"symbol": h.symbol, "qty": h.quantity, "cost": h.avg_cost,
                             "price": price, "value": mv, "pnl": pnl,
                             "pnl_pct": price / h.avg_cost - 1 if price and h.avg_cost else None,
                             "day_pct": price / prev - 1 if price and prev else None,
                             "live": bool(q and q.effective_price)})
                value += mv or 0.0
                unreal += pnl or 0.0
                day += dchg or 0.0
            other = [{"label": k, "value": v} for k, v in a.other.items()]
            value += sum(o["value"] for o in other)
            # A holding with no price would count as $0 (a failed overnight quote
            # once recorded Robinhood at its cash alone). Use the broker's own
            # total instead; with none, the account is flagged and not recorded.
            unpriced = [r["symbol"] for r in rows if r["value"] is None]
            complete = not unpriced
            if unpriced and a.reported_value:
                value, complete = float(a.reported_value), True
                notes.append(f"{a.broker} {a.number}: no live price for {', '.join(unpriced)}; "
                             "showing the broker's reported total")
            elif unpriced:
                notes.append(f"{a.broker} {a.number}: no price for {', '.join(unpriced)}; total is incomplete")
            total += value
            out.append({"broker": a.broker, "name": a.name, "number": a.number, "cash": a.cash,
                        "other": other, "complete": complete,
                        "value": value, "reported_value": a.reported_value, "as_of": a.as_of,
                        "note": a.note,
                        "positions": sorted(rows, key=lambda r: -(r["value"] or 0))})
        return {"ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
                "total": total, "unrealized": unreal, "day": day, "accounts": out,
                "notes": notes, "fidelity_file": fid_path.name if fid_path else None}

    def state(self) -> dict:
        with self._lock:
            if self._state is None or time.monotonic() - self._at >= REFRESH_SECONDS:
                try:
                    self._state = self._read()
                except Exception as exc:  # keep serving the last good state
                    stale = dict(self._state or {})
                    stale["error"] = f"{type(exc).__name__}: {str(exc)[:160]}"
                    self._state = stale
                self._at = time.monotonic()
            return self._state

    RECORD_SECONDS = 300  # one recorded equity point per sleeve every 5 minutes

    def _record(self, sleeve: str, root: Path, row: dict) -> None:
        """Append one equity point to the sleeve's history.jsonl (the file the
        chart and the head-to-head read). The catalyst runner
        records trades, not equity, so the server keeps this curve. Writing it
        never touches the broker and never fails the read."""
        now = time.time()
        if sleeve not in self._recorded:
            last = (self.snapshot.load_history(root) or [{}])[-1].get("ts")
            try:
                self._recorded[sleeve] = dt.datetime.fromisoformat(last).timestamp() if last else 0.0
            except ValueError:
                self._recorded[sleeve] = 0.0
        if now - self._recorded[sleeve] < self.RECORD_SECONDS:
            return
        try:
            root.mkdir(parents=True, exist_ok=True)
            with (root / self.snapshot.HISTORY).open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, default=str) + "\n")
            self._recorded[sleeve] = now
        except OSError as exc:
            print(f"paper history for {sleeve} not recorded: {exc}", flush=True)

    def _read(self, sleeve: str | None = None) -> dict:
        sleeve = sleeve or self.default_sleeve
        if sleeve not in self.sleeves:
            why = "; ".join(f"{k}: {v}" for k, v in self.sleeve_errors.items())
            raise RuntimeError(f"Alpaca paper account {sleeve!r} unavailable ({why or 'not configured'})")
        broker, root = self.sleeves[sleeve]
        pf = broker.portfolio()
        symbols = sorted({p.symbol for p in pf.positions} | {"SPY"})
        quotes = self.quotes(symbols)
        stops = self.runner._load_state(root).get("stops", {})
        positions, invested, unreal = [], 0.0, 0.0
        for p in pf.positions:
            q = quotes.get(p.symbol)
            price = float(q.effective_price) if q and q.effective_price else float(p.last_price or 0)
            cost = float(p.average_buy_price or 0)
            qty = float(p.quantity)
            st = stops.get(p.symbol, {})
            stop = float(st["stop"]) if st.get("stop") else None
            target = float(st["target"]) if st.get("target") else None
            pnl = qty * (price - cost) if cost else None
            prev = float(q.previous_close) if q and q.previous_close else None
            positions.append({
                "symbol": p.symbol, "qty": qty, "cost": cost, "price": price,
                "value": qty * price, "pnl": pnl,
                "pnl_pct": price / cost - 1 if cost else None,
                "day_pct": price / prev - 1 if prev else None,
                "r": (price - cost) / (cost - stop) if stop and cost > stop else None,
                "stop": stop, "target": target,
                "to_stop": price / stop - 1 if stop else None,
                "quote_age": (dt.datetime.now(dt.UTC) - q.provenance.event_time).total_seconds()
                if q else None,
            })
            invested += qty * price
            unreal += pnl or 0.0
        spy = quotes.get("SPY")
        cash = float(pf.cash)
        # Use the same account value as history. The displayed holdings can lack quotes.
        live_value = float(pf.total_value)
        self._record(sleeve, root, {
            "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "value": float(pf.total_value), "cash": cash, "invested": invested,
            "spy": float(spy.effective_price) if spy and spy.effective_price else None,
            "positions": [{k: p[k] for k in ("symbol", "qty", "cost", "price", "value", "pnl", "stop")}
                          for p in positions],
            "account": f"Alpaca paper {sleeve}",
        })
        history = self.snapshot.load_history(root)
        start = history[0] if history else None
        return {
            "ts": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
            "value": live_value,
            "broker_value": float(pf.total_value),
            "cash": cash,
            "invested": invested,
            "unrealized": unreal,
            "start_value": start["value"] if start else None,
            "spy": float(spy.effective_price) if spy and spy.effective_price else None,
            "spy_start": next((h["spy"] for h in history if h.get("spy")), None),
            "positions": sorted(positions, key=lambda x: -x["value"]),
            "orders": [
                {k: leg.get(k) for k in ("symbol", "side", "total_quantity", "filled_quantity",
                                         "limit_price", "status")}
                for leg in broker.open_order_legs()
            ],
            "history": [{"ts": h["ts"], "value": h["value"], "spy": h.get("spy")}
                        for h in history[-3000:]],
            "last_rebalance": self.runner._load_state(root).get("last_rebalance"),
            "sleeve": sleeve, "sleeves": list(self.sleeves),
            "feasibility": self._feasibility(positions, live_value),
            "account": f"Alpaca paper · {sleeve} sleeve",
            "unavailable": self.sleeve_errors,
        }

    @staticmethod
    def _feasibility(positions: list[dict], paper_nav: float) -> dict | None:
        from jarvis.apex.feasibility import nav_observation, scale

        recorded = nav_observation()
        if recorded is None:
            return None
        nav, stamp = recorded
        return {**scale(positions, paper_nav, nav), "as_of": stamp}

    def sleeve_state(self, sleeve: str) -> dict:
        """State for a comparison sleeve (APEX itself goes through state())."""
        if sleeve not in self.sleeves:
            raise KeyError(f"unknown sleeve {sleeve!r}")
        hit = self._sleeve_state.get(sleeve)
        if hit and time.monotonic() - hit[0] < REFRESH_SECONDS:
            return hit[1]
        value = self._read(sleeve)
        self._sleeve_state[sleeve] = (time.monotonic(), value)
        return value

    def compare(self) -> dict:
        """Compare account snapshots only within common five-minute intervals."""
        import math

        empty = {"since": None, "series": {}, "returns": {}}
        if not {"alert", "control"} <= self.sleeves.keys():
            return empty
        hist = {}
        for name in ("alert", "control"):
            rows = self.snapshot.load_history(self.sleeves[name][1])
            buckets = {}
            for r in rows:
                stamp = dt.datetime.fromisoformat(r["ts"])
                if stamp.tzinfo is None or r.get("value") is None or not math.isfinite(r["value"]):
                    return empty
                buckets[int(stamp.timestamp()) // self.RECORD_SECONDS] = r
            hist[name] = buckets
        common = sorted(hist["alert"].keys() & hist["control"].keys())
        if len(common) < 2:
            return empty
        series, returns = {}, {}
        sample = sorted(set(common[::max(1, len(common) // 600)]) | {common[-1]})
        for name in ("alert", "control", "spy"):
            rows = hist["alert" if name == "spy" else name]
            field = "spy" if name == "spy" else "value"
            base = rows[common[0]].get(field)
            if not base or base < 0 or not math.isfinite(base):
                if name == "spy":
                    continue
                return empty
            if name == "spy" and not rows[common[-1]].get(field):
                continue
            series[name] = [
                {"ts": rows[k]["ts"], "v": round(rows[k][field] / base * 100, 3)}
                for k in sample if rows[k].get(field) is not None
            ]
            returns[name] = rows[common[-1]][field] / base - 1
        return {"since": hist["alert"][common[0]]["ts"], "through": hist["alert"][common[-1]]["ts"],
                "series": series, "returns": returns}


# The page itself lives in scripts/web/ (index.html, app.css, app.js).



def serve(args) -> None:
    import secrets

    import web_features as wf

    from jarvis.research.daily_signals import DailySignals

    book = LiveBook(args)
    daily_signals = DailySignals(args.data_root)
    wf._STACK = book.free_stack

    def record_loop() -> None:
        # Exact real-money history: one point every 5 minutes, whether or not
        # any page is open, so the P&L chart has no holes.
        while True:
            from jarvis.heartbeat import beat

            try:
                wf.record_real_snapshot(book.real_state())
                beat("real_recorder")
            except Exception as exc:
                print(f"real snapshot failed: {type(exc).__name__}: {exc}", flush=True)
                beat("real_recorder", ok=False, note=f"{type(exc).__name__}: {exc}")
            time.sleep(300)

    threading.Thread(target=record_loop, daemon=True, name="real-recorder").start()
    jobs = wf.Jobs(args.data_root / "paper/logs")
    chats = wf.ChatStore(args.data_root / "chat")
    usage = wf.UsageTracker(args.data_root / "chat" / "usage.json")
    agents = wf.AgentManager(chats, usage=usage)
    # A fresh secret per server start. Only the page this server renders can
    # read it (other sites cannot read a cross-origin page), so a request that
    # carries it came from the dashboard itself -- not from some other website
    # open in the same browser firing a request at 127.0.0.1.
    token = secrets.token_urlsafe(24)
    allowed_hosts = {f"127.0.0.1:{args.port}", f"localhost:{args.port}"}
    # Remote access via `tailscale serve`: this machine's private *.ts.net
    # name, and the ONE Tailscale login allowed through it. Looked up lazily so
    # the server starts fine before Tailscale is installed or signed in.
    tailnet = {"host": None, "owner": None, "checked": 0.0}

    def tailscale_identity() -> tuple[str | None, str | None]:
        if tailnet["host"] or time.monotonic() - tailnet["checked"] < 300:
            return tailnet["host"], tailnet["owner"]
        tailnet["checked"] = time.monotonic()
        import shutil
        import subprocess

        exe = shutil.which("tailscale") or r"C:\Program Files\Tailscale\tailscale.exe"
        try:
            out = subprocess.run([exe, "status", "--json"], capture_output=True, text=True,
                                 timeout=10, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            st = json.loads(out.stdout)
            me = st.get("Self") or {}
            owner = ((st.get("User") or {}).get(str(me.get("UserID"))) or {}).get("LoginName")
            host = (me.get("DNSName") or "").rstrip(".").lower() or None
            if host and owner:
                tailnet.update(host=host, owner=owner.lower())
        except Exception:
            pass
        return tailnet["host"], tailnet["owner"]
    cache: dict[str, tuple[float, dict]] = {}
    cache_lock = threading.Lock()

    key_locks: dict[str, threading.Lock] = {}
    refreshing: set[str] = set()
    last_visit = [0.0]

    def _rebuild(key: str, build) -> dict:
        # One build per key at a time: concurrent callers wait for it and
        # share the result instead of each hitting the providers.
        with cache_lock:
            lock = key_locks.setdefault(key, threading.Lock())
        with lock:
            value = build()
            with cache_lock:
                cache[key] = (time.monotonic(), value)
            return value

    def cached(key: str, ttl: float, build) -> dict:
        """Stale-while-revalidate: a fresh value is returned as is; a stale one
        is returned immediately while ONE background refresh runs (so a page
        never waits on a slow provider once it has loaded once); only a key
        that has never been built makes the caller wait."""
        with cache_lock:
            hit = cache.get(key)
            if hit and time.monotonic() - hit[0] < ttl:
                return hit[1]
            if hit and key not in refreshing:
                refreshing.add(key)
                stale = True
            else:
                stale = bool(hit)
        if hit and stale:
            def refresh() -> None:
                try:
                    _rebuild(key, build)
                except Exception as exc:
                    print(f"refresh {key} failed: {type(exc).__name__}: {exc}", flush=True)
                finally:
                    with cache_lock:
                        refreshing.discard(key)

            threading.Thread(target=refresh, daemon=True, name=f"refresh:{key}").start()
            return hit[1]
        if hit:
            return hit[1]
        return _rebuild(key, build)

    # Views most pages open with. Warmed at start, and kept warm while anyone
    # has used the site in the last 10 minutes (no provider calls when idle).
    warm_views = {
        "state": (4, lambda: book.state()),
        "real": (15, lambda: book.real_state()),
        "market": (300, lambda: wf.market_view(book)),
        "macro": (1800, lambda: wf.macro_view(book)),
        "sectors": (30, lambda: wf.sectors_view(book)),
        "mnews": (300, lambda: wf.market_news_view(book)),
        "research": (60, lambda: wf.research_view()),
        "map": (300, lambda: wf.map_view()),
        "news": (900, lambda: wf.news_view(book, held_symbols())),
    }

    def warm_loop() -> None:
        first = True
        while True:
            if first or time.monotonic() - last_visit[0] < 600:
                for key, (ttl, build) in warm_views.items():
                    try:
                        cached(key, ttl, build)
                    except Exception as exc:
                        print(f"warm {key} failed: {type(exc).__name__}: {exc}", flush=True)
                for sym in ("SPY", "QQQ", "IWM"):
                    try:
                        cached(f"bars:{sym}:1D", 5, lambda sym=sym: wf.chart_bars(book, sym, "1D"))
                    except Exception as exc:
                        print(f"warm bars {sym} failed: {type(exc).__name__}: {exc}", flush=True)
                first = False
            time.sleep(20)

    threading.Thread(target=warm_loop, daemon=True, name="warm").start()

    def held_symbols() -> list[str]:
        syms = {p["symbol"] for p in (book.state().get("positions") or [])}
        for a in (book.real_state().get("accounts") or []):
            syms |= {p["symbol"] for p in a.get("positions", [])}
        return sorted(syms)

    class Handler(BaseHTTPRequestHandler):
        def _send(self, body: bytes, ctype: str, code: int = 200, cache_control: str = "no-store",
                  etag: str | None = None) -> None:
            if etag and self.headers.get("If-None-Match") == etag:
                self.send_response(304)
                self.send_header("ETag", etag)
                self.send_header("Cache-Control", cache_control)
                self.end_headers()
                return
            gz = len(body) > 1024 and "gzip" in (self.headers.get("Accept-Encoding") or "")
            if gz:
                body = gzip.compress(body, compresslevel=5)
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", cache_control)
            if etag:
                self.send_header("ETag", etag)
            if gz:
                self.send_header("Content-Encoding", "gzip")
                self.send_header("Vary", "Accept-Encoding")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _host_ok(self) -> bool:
            # DNS-rebinding guard: a hostile domain that resolves to 127.0.0.1
            # arrives with ITS name in the Host header, and is refused.
            host = (self.headers.get("Host") or "").lower()
            if host in allowed_hosts:
                return True
            # Remote, through `tailscale serve` only: the request must name this
            # machine's tailnet host AND carry the identity header Tailscale
            # adds for the signed-in user, matching the machine's own owner.
            ts_host, owner = tailscale_identity()
            login = (self.headers.get("Tailscale-User-Login") or "").lower()
            if ts_host and host.split(":")[0] == ts_host and owner and login == owner:
                return True
            self._send(b"forbidden", "text/plain", 403)
            return False

        def _origin_ok(self, origin: str | None) -> bool:
            if not origin:
                return True
            where = origin.split("//")[-1].lower()
            ts_host, _ = tailscale_identity()
            return where in allowed_hosts or (ts_host is not None and where.split(":")[0] == ts_host)

        def _json(self, build) -> None:
            try:
                self._send(json.dumps(build(), default=str).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode(),
                           "application/json", 500)

        def do_POST(self):
            if not self._host_ok():
                return
            origin = self.headers.get("Origin")
            if (self.headers.get("X-JARVIS-Token") != token
                    or not self._origin_ok(origin)
                    or "application/json" not in (self.headers.get("Content-Type") or "")):
                self._send(b"forbidden", "text/plain", 403)
                return
            length = min(int(self.headers.get("Content-Length") or 0), 200_000)
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except ValueError:
                self._send(b"bad json", "text/plain", 400)
                return
            if self.path == "/api/backtest":
                self._json(lambda: wf.run_backtest(args.data_root, body))
            elif self.path == "/api/screen":
                self._json(lambda: wf.screen(book, body))
            elif self.path == "/api/chats/delete":
                self._json(lambda: chats.delete(str(body.get("id") or "")))
            elif self.path == "/api/action":
                self._json(lambda: jobs.start(str(body.get("name") or "")))
            elif self.path == "/api/agents/send":
                message = str(body.get("message") or "")[:20_000]
                self._json(lambda: agents.send(message, str(body.get("agent_id") or "") or None,
                                               str(body.get("session_id") or "") or None,
                                               str(body.get("model") or ""),
                                               str(body.get("effort") or "")))
            elif self.path == "/api/agents/warm":
                self._json(lambda: agents.warm(str(body.get("agent_id") or "") or None,
                                               str(body.get("model") or ""),
                                               str(body.get("effort") or "")))
            elif self.path == "/api/agents/stop":
                self._json(lambda: agents.stop(str(body.get("agent_id") or "")))
            elif self.path == "/api/agents/dismiss":
                self._json(lambda: agents.dismiss(str(body.get("agent_id") or "")))
            elif self.path == "/api/terminal/open":
                self._json(wf.open_terminal)
            elif self.path == "/api/chat":
                # The single-stream form, kept for older pages: the turn runs as
                # an agent (so it shows in Agents and finishes and is saved even
                # if the browser goes away), and this relays its events.
                message = str(body.get("message") or "").strip()[:20_000]
                if not message:
                    self._send(b"empty", "text/plain", 400)
                    return
                started = agents.send(message, None, body.get("session_id") or None)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()

                def emit(event: dict) -> bool:
                    try:
                        self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
                        self.wfile.flush()
                        return True
                    except OSError:
                        return False

                if "error" in started:
                    emit({"type": "error", "text": started["error"]})
                    emit({"type": "done", "session_id": body.get("session_id"), "error": True})
                    return
                agent_id, since = started["agent"]["id"], 0
                while True:
                    state = agents.events(agent_id, since)
                    if "error" in state:
                        return
                    for event in state["events"]:
                        if not emit(event):
                            return
                    since = state["next"]
                    if state["status"] != "working":
                        return
                    time.sleep(0.25)
            else:
                self._send(b"not found", "text/plain", 404)

        def do_GET(self):
            if not self._host_ok():
                return
            from urllib.parse import parse_qs, urlparse

            url = urlparse(self.path)
            qs = {k: v[0] for k, v in parse_qs(url.query).items()}
            web = REPO / "scripts/web"
            last_visit[0] = time.monotonic()
            if url.path in ("/sw.js", "/manifest.webmanifest"):
                # Served from the root so the service worker's scope is the whole site.
                target = web / url.path.lstrip("/")
                ctype = "text/javascript" if url.path.endswith(".js") else "application/manifest+json"
                self._send(target.read_bytes(), ctype + "; charset=utf-8", cache_control="no-cache")
            elif url.path in ("/", "/index.html"):
                html = (web / "index.html").read_text(encoding="utf-8")
                # Version stamp from the asset files: an edit changes the URLs, so the
                # service worker's cached copies are never served for new code.
                ver = "{:x}".format(max((web / f).stat().st_mtime_ns for f in ("app.js", "app.css")))
                self._send(html.replace("__TOKEN__", token).replace("__V__", ver).encode("utf-8"),
                           "text/html; charset=utf-8")
            elif url.path.startswith("/static/"):
                name = url.path.rsplit("/", 1)[-1]
                types = {".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8",
                         ".svg": "image/svg+xml", ".png": "image/png"}
                ext = "." + name.rsplit(".", 1)[-1] if "." in name else ""
                target = web / name
                if ext in types and target.is_file() and target.parent == web:
                    st = target.stat()
                    # Revalidated every load (ETag -> 304), so an edit shows on reload.
                    self._send(target.read_bytes(), types[ext], cache_control="no-cache",
                               etag=f'"{st.st_mtime_ns:x}-{st.st_size:x}"')
                else:
                    self._send(b"not found", "text/plain", 404)
            elif url.path == "/api/bars":
                sym, rng = qs.get("symbol", "SPY"), qs.get("range", "1D")
                self._json(lambda: cached(f"bars:{sym}:{rng}", 5 if rng == "1D" else 60,
                                          lambda: wf.chart_bars(book, sym, rng)))
            elif url.path == "/api/quotes":
                syms = [x for x in qs.get("symbols", "SPY").split(",") if x][:60]
                key = "quotes:" + ",".join(sorted(syms))
                self._json(lambda: cached(key, 4, lambda: wf.quotes_view(book, syms)))
            elif url.path in ("/api/sectors", "/api/macro", "/api/news/market"):
                key = {"/api/sectors": "sectors", "/api/macro": "macro", "/api/news/market": "mnews"}[url.path]
                self._json(lambda: cached(key, *warm_views[key]))
            elif url.path == "/api/logo":
                try:
                    found = wf.logo_bytes(book, qs.get("symbol", ""))
                except Exception:
                    found = None
                if found:
                    self._send(found[0], found[1], cache_control="private, max-age=604800")
                else:
                    self._send(b"", "text/plain", 404, cache_control="private, max-age=3600")
            elif url.path == "/api/symbol":
                sym = qs.get("symbol", "SPY")
                self._json(lambda: cached(f"sym:{sym}", 120, lambda: wf.symbol_view(book, sym)))
            elif url.path == "/api/real/history":
                rng, est, brk = qs.get("range", "1M"), qs.get("estimate") == "1", qs.get("broker", "all")
                self._json(lambda: cached(f"rhist:{rng}:{est}:{brk}", 30,
                                          lambda: wf.real_history(book, rng, est, brk)))
            elif url.path == "/api/agents":
                self._json(agents.list)
            elif url.path == "/api/chat/meta":
                self._json(lambda: {"models": wf.CHAT_MODELS, "usage": usage.snapshot()})
            elif url.path.startswith("/api/agents/"):
                aid = url.path.rsplit("/", 1)[-1]
                since = int(qs["since"]) if qs.get("since", "").isdigit() else 0
                turn = int(qs["turn"]) if qs.get("turn", "").isdigit() else None
                wait = float(qs["wait"]) if qs.get("wait", "").isdigit() else 0.0
                self._json(lambda: agents.events(aid, since, turn, wait))
            elif url.path == "/api/chats":
                self._json(lambda: {"chats": chats.list(qs.get("q", ""))})
            elif url.path.startswith("/api/chats/"):
                self._json(lambda: chats.get(url.path.rsplit("/", 1)[-1]))
            elif url.path == "/api/tape":
                self._json(lambda: {"symbols": wf.TAPE})
            elif self.path.startswith("/api/job/"):
                self._json(lambda: jobs.get(self.path.rsplit("/", 1)[-1]))
            elif self.path.startswith("/api/controls"):
                self._json(wf.controls_view)
            elif url.path == "/api/state" and "sleeve" in qs and qs["sleeve"] not in book.sleeves:
                self._json(lambda: {"error": "Requested paper account unavailable."})
            elif (url.path == "/api/state" and qs.get("sleeve") in book.sleeves
                  and qs["sleeve"] != book.default_sleeve):
                sleeve = qs["sleeve"]
                self._json(lambda: cached(f"state:{sleeve}", 4, lambda: book.sleeve_state(sleeve)))
            elif url.path == "/api/signal-performance":
                self._json(lambda: daily_signals.view(dt.datetime.now(dt.UTC)))
            elif url.path == "/api/timing":
                from jarvis.apex.timing_coverage import timing_coverage

                self._json(lambda: timing_coverage(book.root, dt.datetime.now(dt.UTC)))
            elif url.path == "/api/health":
                from jarvis.core.clock import current_session, utc_now
                from jarvis.core.enums import MarketSession
                from jarvis.heartbeat import status as hb_status
                from jarvis.readiness import readiness_warnings

                def health() -> dict:
                    rel = args.data_root / "paper" / "release.json"
                    return {"jobs": hb_status(market_open=current_session() is MarketSession.REGULAR),
                            "release": json.loads(rel.read_text(encoding="utf-8")) if rel.exists() else None,
                            "exceptions": wf.exceptions(book)}

                # A previous successful poll must not mask a newly disabled job.
                self._json(lambda: {
                    **cached("health", 30, health),
                    "readiness": readiness_warnings(args.data_root, utc_now()),
                })
            elif url.path == "/api/apex/why":
                syms = sorted({x.strip().upper() for x in qs.get("symbols", "").split(",") if x.strip()})[:40]
                self._json(lambda: cached("apexwhy:" + ",".join(syms), 3600, lambda: wf.apex_breakdown(syms)))
            elif url.path == "/api/tax":
                self._json(lambda: cached("tax", 3600, lambda: wf.tax_view(book)))
            elif url.path == "/api/sma200":
                from jarvis.apex import sma200

                self._json(lambda: cached("sma200", 600, lambda: sma200.latest() or {}))
            elif url.path == "/api/compare":
                self._json(lambda: cached("compare", 60, book.compare))
            elif url.path in ("/api/research", "/api/map", "/api/market", "/api/news", "/api/real", "/api/state"):
                key = url.path.rsplit("/", 1)[-1]
                try:
                    body = json.dumps(cached(key, *warm_views[key]), default=str).encode("utf-8")
                    self._send(body, "application/json")
                except Exception:
                    self._send(json.dumps({"error": traceback.format_exc()[-300:]}).encode(),
                               "application/json", 500)
            else:
                self._send(b"not found", "text/plain", 404)

        def log_message(self, *a):  # quiet: one line per 5 s would flood the log
            return

    # Ignore console Ctrl+C / Ctrl+Break. The server runs from a scheduled task
    # and was once stopped by a stray console signal from an unrelated command;
    # stopping the task still ends it (that is a process kill, not a signal).
    import signal

    for sig in ("SIGINT", "SIGBREAK"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), signal.SIG_IGN)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    threading.Thread(target=daily_signals.run, daemon=True, name="daily-signals").start()
    print(f"JARVIS: http://127.0.0.1:{args.port}  (local only; chat has full access except "
          "real-money orders)", flush=True)
    server.serve_forever()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--data-root", type=Path, default=REPO / "data")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--market-token-dir", type=Path, default=REPO / "conf")
    args = parser.parse_args()
    # Every data path in the package resolves through JARVIS_DATA_ROOT (jarvis/paths.py);
    # set it before any jarvis module is imported.
    os.environ.setdefault("JARVIS_DATA_ROOT", str(args.data_root))
    serve(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
