import price_source as ps
import valuation as val


def test_current_price_prefers_webull(monkeypatch):
    monkeypatch.setattr(ps, "_webull_snapshot_price", lambda t: 100.0)
    monkeypatch.setattr(ps, "_yfinance_last", lambda t: 99.0)  # should be ignored
    rp = ps.current_price("XYZ", allow_cache=False)
    assert rp.price == 100.0
    assert rp.source == "webull" and "real-time" in rp.freshness


def test_current_price_falls_back_to_yfinance(monkeypatch):
    monkeypatch.setattr(ps, "_webull_snapshot_price", lambda t: None)
    monkeypatch.setattr(ps, "_yfinance_last", lambda t: 99.0)
    rp = ps.current_price("XYZ", allow_cache=False)
    assert rp.price == 99.0
    assert rp.source == "yfinance" and "delayed" in rp.freshness


def test_current_price_unavailable_never_raises(monkeypatch):
    monkeypatch.setattr(ps, "_webull_snapshot_price", lambda t: None)
    monkeypatch.setattr(ps, "_yfinance_last", lambda t: None)
    rp = ps.current_price("XYZ", allow_cache=False)
    assert rp.price is None and rp.freshness == "unavailable"


def test_current_price_webull_error_does_not_propagate(monkeypatch):
    # a raising webull path must be swallowed and fall through, not crash callers
    def boom(t):
        raise RuntimeError("token lapsed")
    monkeypatch.setattr(ps, "_webull_snapshot_price",
                        lambda t: (_ for _ in ()).throw(RuntimeError("x")))
    monkeypatch.setattr(ps, "_yfinance_last", lambda t: 50.0)
    rp = ps.current_price("XYZ", allow_cache=False)
    assert rp.price == 50.0  # fell back cleanly


def test_current_price_cached_within_ttl(monkeypatch):
    calls = {"n": 0}
    def counting(t):
        calls["n"] += 1
        return 100.0
    monkeypatch.setattr(ps, "_webull_snapshot_price", counting)
    ps._RT_CACHE.clear()
    ps.current_price("CACHEME")
    ps.current_price("CACHEME")   # within TTL -> no second backend call
    assert calls["n"] == 1


def test_fetch_fundamentals_realtime_overrides_price(monkeypatch):
    # yfinance info gives a stale price; realtime=True must override it + label it
    info = {"currentPrice": 90.0, "marketCap": 1e11}
    monkeypatch.setattr(ps, "current_price",
                        lambda t: ps.RealtimePrice(t, 111.0, "real-time (webull)", "webull", "now"))
    f = val.fetch_fundamentals("XYZ", info=info, realtime=True)
    assert f.price == 111.0
    assert f.price_freshness == "real-time (webull)"


def test_fetch_fundamentals_default_is_not_realtime(monkeypatch):
    # default (batch path) must NOT call the realtime source -> stays on yfinance price
    info = {"currentPrice": 90.0, "marketCap": 1e11}
    def should_not_run(t):
        raise AssertionError("batch path must not hit the real-time source")
    monkeypatch.setattr(ps, "current_price", should_not_run)
    f = val.fetch_fundamentals("XYZ", info=info)   # realtime defaults False
    assert f.price == 90.0
    assert f.price_freshness is None
