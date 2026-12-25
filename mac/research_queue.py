"""
Research queue — a DORADO-style calculator for WHERE to spend research effort.

Source: Chen, Kogan, Lo, Xu & Zhang, "DORADO: Dynamic Optimization of R&D
Options" (MIT LFE). The paper manages a portfolio of correlated long-shot R&D
projects by testing them sequentially, updating each project's probability of
success (PoS) from prior outcomes, and abandoning a group once its value hits 0.

Jarvis's signal research IS such a portfolio:
  * each hypothesis is a long shot (most "edges" are not real),
  * testing costs real effort / data subscriptions,
  * outcomes are correlated — ideas built on the same data/mechanism tend to
    fail together (the free-event-data block: insider, PEAD, earnings timing).

So hypotheses are grouped into BLOCKS. This module answers, per block:
  "Given what has already passed / failed (here AND in other blocks), what is the
   PoS of the next idea in this block, and is it still worth testing?"

Model (exactly the paper's Gaussian copula with block correlation):
    latent z_i = a*G + b*F_block + c*e_i      a^2 = rho_across
                                              b^2 = rho_within - rho_across
                                              c^2 = 1 - rho_within
    success_i  <=>  z_i > Phi^-1(1 - prior_pos_block)
G is a research-wide factor ("can my process find edge at all"); F_block is
the block's shared mechanism. Conditional PoS is computed by exact numerical
integration over (G, F) — deterministic, no Monte Carlo noise.

Decision (the paper's Bellman equation, eq. 4, cost of one test = 1 unit):
    V(k, m) = max(0,  P(k,m)*R - 1  +  beta*[P*V(k+1,m+1) + (1-P)*V(k,m+1)] )
R = payoff/cost ratio: what an ADOPTED edge is worth, in units of one test.
  * V > 0 and P*R - 1 > 0  -> TEST NEXT (worth it on its own)
  * V > 0 and P*R - 1 <= 0 -> TEST NEXT (only for what it teaches = option value)
  * V == 0                 -> ABANDON BLOCK
Because R is a judgement call, every block also reports its BREAKEVEN R: the
smallest payoff/cost ratio at which testing the block is still worth it.

Honest scope (keep these in the report, never hide them):
  * prior_pos, rho_within, rho_across and R are DECLARED ASSUMPTIONS, not
    estimates — there is no dataset of "retail signal ideas that worked".
  * This allocates research EFFORT. It never sizes a position and never
    promotes a signal: adoption still goes only through research_governance.
  * The paper treats successes as additive; a 2nd edge in a block you already
    have an edge in is probably worth less (overlap). Not modelled.
  * Outcome = "tradable edge adopted". WATCHLIST ("real information, not
    tradable") counts as a FAILURE here, because it can't be traded.

Pure + unit-tested. Persists to ~/.research_queue.json; seeded from the
honest-verdict ledger the first time it runs.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.stats import norm

QUEUE_PATH = Path.home() / ".research_queue.json"

OUTCOMES = ("success", "failure", "pending", "inconclusive")

# --------------------------------------------------------------------------- #
# declared assumptions (NOT estimates) — change them, don't tune them per block
# --------------------------------------------------------------------------- #
DEFAULT_PRIOR_POS = 0.10        # chance a fresh hypothesis is a real tradable edge
DEFAULT_RHO_WITHIN = 0.40       # paper's empirical within-block value was 0.41 (drugs)
DEFAULT_RHO_ACROSS = 0.10       # paper's across-block value (drugs)
DEFAULT_PAYOFF_COST = 10.0      # adopted edge worth 10x the cost of one test
DEFAULT_HORIZON = 3             # ideas you'd try in a block with nothing queued
DEFAULT_DISCOUNT = 1.0          # research cycles are weeks; no time discount

_GRID = np.linspace(-7.0, 7.0, 401)
_LOG_PDF = norm.logpdf(_GRID) + math.log(_GRID[1] - _GRID[0])


@dataclass
class Block:
    name: str
    description: str = ""
    prior_pos: float = DEFAULT_PRIOR_POS
    payoff_cost_ratio: float = DEFAULT_PAYOFF_COST
    horizon: int = DEFAULT_HORIZON


@dataclass
class Hypothesis:
    hid: str
    block: str
    outcome: str = "pending"        # success | failure | pending | inconclusive
    note: str = ""
    source: str = ""                # module / study that produced the verdict


@dataclass
class QueueConfig:
    rho_within: float = DEFAULT_RHO_WITHIN
    rho_across: float = DEFAULT_RHO_ACROSS
    discount: float = DEFAULT_DISCOUNT


@dataclass
class Queue:
    config: QueueConfig = field(default_factory=QueueConfig)
    blocks: dict = field(default_factory=dict)          # name -> Block
    hypotheses: list = field(default_factory=list)      # [Hypothesis]


@dataclass
class BlockReport:
    block: str
    tested: int
    successes: int
    pending: list
    prior_pos: float
    pos_now: float                  # with this block's AND other blocks' evidence
    pos_own_only: float             # this block's evidence only (shows contagion)
    myopic_ev: float                # P*R - 1 for the very next test, in test-units
    value: float                    # Bellman V >= 0 over the horizon
    info_value: float               # value - max(0, myopic_ev)
    breakeven_ratio: float          # smallest R with V > 0 (inf if none <= 1e5)
    payoff_cost_ratio: float
    horizon: int
    hypothetical: bool              # True when nothing is queued in the block
    verdict: str
    sensitivity: dict = field(default_factory=dict)     # rho_within -> pos_now


# --------------------------------------------------------------------------- #
# the copula model
# --------------------------------------------------------------------------- #
def _validate(cfg: QueueConfig) -> None:
    if not (0.0 <= cfg.rho_across <= cfg.rho_within < 1.0):
        raise ValueError("need 0 <= rho_across <= rho_within < 1 "
                         f"(got across={cfg.rho_across}, within={cfg.rho_within})")


class _Model:
    """Grids + per-block log-likelihoods for one (queue, config) snapshot."""

    def __init__(self, blocks: dict, counts: dict, cfg: QueueConfig):
        _validate(cfg)
        a = math.sqrt(cfg.rho_across)
        b = math.sqrt(cfg.rho_within - cfg.rho_across)
        c = math.sqrt(1.0 - cfg.rho_within)
        G = _GRID[:, None]
        F = _GRID[None, :]
        self.logq, self.log1mq, self.logL = {}, {}, {}
        for name, blk in blocks.items():
            if not (0.0 < blk.prior_pos < 1.0):
                raise ValueError(f"block {name}: prior_pos must be in (0,1)")
            t = norm.ppf(1.0 - blk.prior_pos)
            arg = (a * G + b * F - t) / c
            self.logq[name] = norm.logcdf(arg)
            self.log1mq[name] = norm.logcdf(-arg)
            k, m = counts.get(name, (0, 0))
            # log L_b(G) = log sum_F phi(F) q^k (1-q)^(m-k)
            self.logL[name] = logsumexp(
                _LOG_PDF[None, :] + k * self.logq[name] + (m - k) * self.log1mq[name],
                axis=1)

    def log_prior_G(self, block: str, own_only: bool) -> np.ndarray:
        """Posterior over the research-wide factor G from the OTHER blocks."""
        lw = _LOG_PDF.copy()
        if not own_only:
            for name, ll in self.logL.items():
                if name != block:
                    lw = lw + ll
        return lw

    def pos(self, block: str, k: int, m: int, own_only: bool = False,
            _lwG: np.ndarray | None = None) -> float:
        """P(next idea in `block` succeeds | k successes in m tests in this block,
        plus every other block's record unless own_only)."""
        lwG = self.log_prior_G(block, own_only) if _lwG is None else _lwG
        lq, l1q = self.logq[block], self.log1mq[block]
        logW = lwG[:, None] + _LOG_PDF[None, :] + k * lq + (m - k) * l1q
        return float(np.exp(logsumexp(logW + lq) - logsumexp(logW)))


def _counts(q: Queue) -> dict:
    out = {name: [0, 0] for name in q.blocks}
    for h in q.hypotheses:
        if h.block not in out:
            continue
        if h.outcome == "success":
            out[h.block][0] += 1
            out[h.block][1] += 1
        elif h.outcome == "failure":
            out[h.block][1] += 1
    return {k: tuple(v) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# the decision: Bellman value of continuing to test a block
# --------------------------------------------------------------------------- #
def _block_value(pos_fn, k0: int, m0: int, horizon: int, ratio: float,
                 beta: float) -> float:
    """V at the current state with `horizon` tests left (paper eq. 4/5)."""
    memo: dict = {}

    def V(s: int, j: int) -> float:       # s extra successes in j extra tests
        if j >= horizon:
            return 0.0
        key = (s, j)
        if key not in memo:
            P = pos_fn(k0 + s, m0 + j)
            cont = P * V(s + 1, j + 1) + (1.0 - P) * V(s, j + 1)
            memo[key] = max(0.0, P * ratio - 1.0 + beta * cont)
        return memo[key]

    return V(0, 0)


def _breakeven(pos_fn, k0, m0, horizon, beta, hi: float = 1e5) -> float:
    if horizon <= 0 or _block_value(pos_fn, k0, m0, horizon, hi, beta) <= 0:
        return math.inf
    lo_r, hi_r = 1.0, hi
    if _block_value(pos_fn, k0, m0, horizon, lo_r, beta) > 0:
        return lo_r
    for _ in range(60):                     # V is monotone in R -> bisect (log)
        mid = math.sqrt(lo_r * hi_r)
        if _block_value(pos_fn, k0, m0, horizon, mid, beta) > 0:
            hi_r = mid
        else:
            lo_r = mid
    return hi_r


def analyze(q: Queue, sensitivity: tuple = (0.2, 0.4, 0.6)) -> list[BlockReport]:
    cfg = q.config
    counts = _counts(q)
    model = _Model(q.blocks, counts, cfg)
    reports = []
    for name, blk in q.blocks.items():
        k0, m0 = counts[name]
        pending = [h.hid for h in q.hypotheses
                   if h.block == name and h.outcome == "pending"]
        hypothetical = not pending
        horizon = blk.horizon if hypothetical else len(pending)
        lwG = model.log_prior_G(name, own_only=False)
        cache: dict = {}

        def pos_fn(k, m, _lwG=lwG, _name=name, _cache=cache):
            if (k, m) not in _cache:
                _cache[(k, m)] = model.pos(_name, k, m, _lwG=_lwG)
            return _cache[(k, m)]

        p_now = pos_fn(k0, m0)
        p_own = model.pos(name, k0, m0, own_only=True)
        myopic = p_now * blk.payoff_cost_ratio - 1.0
        value = _block_value(pos_fn, k0, m0, horizon, blk.payoff_cost_ratio,
                             cfg.discount)
        be = _breakeven(pos_fn, k0, m0, horizon, cfg.discount)
        if value <= 1e-12:
            verdict = "ABANDON BLOCK"
        elif myopic > 0:
            verdict = "TEST NEXT"
        else:
            verdict = "TEST NEXT (for information only)"

        sens = {}
        for rw in sensitivity:
            alt = QueueConfig(rho_within=rw, rho_across=min(cfg.rho_across, rw),
                              discount=cfg.discount)
            sens[rw] = _Model(q.blocks, counts, alt).pos(name, k0, m0)

        reports.append(BlockReport(
            block=name, tested=m0, successes=k0, pending=pending,
            prior_pos=blk.prior_pos, pos_now=p_now, pos_own_only=p_own,
            myopic_ev=myopic, value=value, info_value=value - max(0.0, myopic),
            breakeven_ratio=be, payoff_cost_ratio=blk.payoff_cost_ratio,
            horizon=horizon, hypothetical=hypothetical, verdict=verdict,
            sensitivity=sens))
    return reports


# --------------------------------------------------------------------------- #
# seed: the honest-verdict ledger (README §4 + research notes), as of 2026-06-14
# --------------------------------------------------------------------------- #
DEFAULT_BLOCKS = [
    Block("technical_entry", "price/volume entry rules, score weights, regime filters"),
    Block("exits_sizing", "position management: stops, grace, trailing, sizing"),
    Block("free_event_data", "free public event data: Form 4, earnings dates/reactions"),
    Block("pit_fundamentals", "point-in-time estimates/revisions/fundamentals (paid data)"),
]

DEFAULT_HYPOTHESES = [
    Hypothesis("swing_score_breakout_entry", "technical_entry", "failure",
               "no technical-entry alpha", "swing_backtest 2026-06-12"),
    Hypothesis("swing_timing_alpha_bull", "technical_entry", "failure",
               "bull-regime alpha ~0.00%", "swing_backtest 2026-06-12"),
    Hypothesis("score_component_reweighting", "technical_entry", "failure",
               "no component cleared +/-0.4%/trade", "swing_calibration"),
    Hypothesis("strict_bull_regime_filter", "technical_entry", "failure",
               "in-sample only (H2 -0.10%)", "edge_research 2026-06-13"),
    Hypothesis("full_system_final_exam", "technical_entry", "failure",
               "untouched 2023-12..2026-06: Sharpe 0.01, alpha vs SPY -15.9%/yr",
               "final_exam"),
    Hypothesis("grace_window_exit", "exits_sizing", "success",
               "positive in both OOS halves (standing edge)", "edge_research 2026-06-13"),
    Hypothesis("trailing_stop_return_enhancer", "exits_sizing", "failure",
               "H2 2022-2026 Sharpe -0.85; risk tool, not return enhancer",
               "edge_research 2026-06-13"),
    Hypothesis("conviction_sizing", "exits_sizing", "inconclusive",
               "safe leverage, not alpha (excluded from the update)",
               "edge_research 2026-06-13"),
    Hypothesis("insider_open_market_buy", "free_event_data", "failure",
               "WATCHLIST: real info, not tradable (costs + 38% unpriceable)",
               "insider_verdict 2026-06-14"),
    Hypothesis("pead_price_reaction", "free_event_data", "failure",
               "no edge, every cell |t|<1.5", "pead_study 2026-06-14"),
    Hypothesis("earnings_proximity_timing", "free_event_data", "failure",
               "no robust OOS alpha (H1+/H2- collapse)", "edge_research 2026-06-13"),
    Hypothesis("eps_revision_momentum", "pit_fundamentals", "pending",
               "needs paid point-in-time estimates (e.g. FMP)", "earnings_revision_engine"),
    Hypothesis("true_sue_pead", "pit_fundamentals", "pending",
               "needs estimate history for real SUE", "pead_study scope note"),
    Hypothesis("cross_sectional_alpha_rank_full", "pit_fundamentals", "pending",
               "full blend needs PIT quality/value/revisions", "cross_sectional_alpha"),
]


def default_queue() -> Queue:
    return Queue(QueueConfig(),
                 {b.name: Block(**asdict(b)) for b in DEFAULT_BLOCKS},
                 [Hypothesis(**asdict(h)) for h in DEFAULT_HYPOTHESES])


# --------------------------------------------------------------------------- #
# persistence
# --------------------------------------------------------------------------- #
def load_queue(path: Path = QUEUE_PATH) -> Queue:
    if not path.exists():
        return default_queue()
    raw = json.loads(path.read_text())
    return Queue(QueueConfig(**raw.get("config", {})),
                 {n: Block(**b) for n, b in raw.get("blocks", {}).items()},
                 [Hypothesis(**h) for h in raw.get("hypotheses", [])])


def save_queue(q: Queue, path: Path = QUEUE_PATH) -> None:
    path.write_text(json.dumps({
        "config": asdict(q.config),
        "blocks": {n: asdict(b) for n, b in q.blocks.items()},
        "hypotheses": [asdict(h) for h in q.hypotheses],
    }, indent=2))


def record_outcome(hid: str, block: str, outcome: str, note: str = "",
                   source: str = "", path: Path = QUEUE_PATH) -> Queue:
    """Upsert one hypothesis; creates the block (default assumptions) if new."""
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
    q = load_queue(path)
    if block not in q.blocks:
        q.blocks[block] = Block(block)
    for h in q.hypotheses:
        if h.hid == hid:
            h.block, h.outcome = block, outcome
            h.note = note or h.note
            h.source = source or h.source
            break
    else:
        q.hypotheses.append(Hypothesis(hid, block, outcome, note, source))
    save_queue(q, path)
    return q


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def _fmt_ratio(x: float) -> str:
    return "never (<=1e5x)" if math.isinf(x) else f">= {x:.0f}x"


def format_report(q: Queue, reports: list[BlockReport]) -> str:
    c = q.config
    lines = [
        "RESEARCH QUEUE - DORADO block calculator (allocates research EFFORT, never position size)",
        f"assumptions (declared, not estimated): rho_within={c.rho_within:.2f}  "
        f"rho_across={c.rho_across:.2f}  discount={c.discount:.2f}",
        "",
        f"{'block':<18}{'tested':>7}{'wins':>5}{'prior':>8}{'PoS now':>9}{'own-only':>10}"
        f"{'R used':>8}  {'breakeven R':<15}verdict",
    ]
    for r in reports:
        lines.append(
            f"{r.block:<18}{r.tested:>7}{r.successes:>5}{r.prior_pos:>8.1%}"
            f"{r.pos_now:>9.1%}{r.pos_own_only:>10.1%}{r.payoff_cost_ratio:>7.0f}x  "
            f"{_fmt_ratio(r.breakeven_ratio):<15}{r.verdict}")
    lines.append("")
    for r in reports:
        sens = "  ".join(f"rho_w={k:.1f}: {v:.1%}" for k, v in r.sensitivity.items())
        nxt = (f"next: {r.pending[0]}" if r.pending else
               f"no queued idea - verdict is for a NEW idea (horizon {r.horizon})")
        lines.append(f"[{r.block}] {nxt}")
        lines.append(f"    next-test EV {r.myopic_ev:+.2f} units | option value V {r.value:.2f} "
                     f"(info value {r.info_value:.2f}) over {r.horizon} test(s)")
        lines.append(f"    PoS sensitivity: {sens}")
    lines += [
        "",
        "R = what an ADOPTED edge is worth in units of one test's cost (judgement call;",
        "read 'breakeven R' - the verdict flips there). 'own-only' ignores other blocks;",
        "the gap to 'PoS now' is how much failures ELSEWHERE lowered this block.",
        "Adoption still goes ONLY through research_governance. Watchlist = failure here.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--record", nargs=3, metavar=("HID", "BLOCK", "OUTCOME"),
                    help=f"record a hypothesis outcome {OUTCOMES}")
    ap.add_argument("--note", default="")
    ap.add_argument("--source", default="")
    ap.add_argument("--save", action="store_true",
                    help="write the (seeded) queue to ~/.research_queue.json")
    ap.add_argument("--rho-within", type=float)
    ap.add_argument("--rho-across", type=float)
    ap.add_argument("--ratio", type=float, help="override payoff/cost R for every block")
    a = ap.parse_args(argv)

    if a.record:
        q = record_outcome(*a.record, note=a.note, source=a.source)
    else:
        q = load_queue()
        if a.save:
            save_queue(q)
    if a.rho_within is not None:
        q.config.rho_within = a.rho_within
    if a.rho_across is not None:
        q.config.rho_across = a.rho_across
    if a.ratio is not None:
        for b in q.blocks.values():
            b.payoff_cost_ratio = a.ratio
    print(format_report(q, analyze(q)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
