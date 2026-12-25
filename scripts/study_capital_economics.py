"""At what account size does any of this pay for itself?

The project has said "capital dominates" repeatedly without doing the
arithmetic. This does it, because the answer changes what is worth building and
it is not a matter of opinion.

The structure is simple and unforgiving. Trading costs are **proportional** --
21.6bps of whatever is traded -- so they neither help nor hurt small accounts.
The data subscription is **fixed**. A fixed cost against a proportional return
is a hurdle that falls as capital rises, and at small enough capital no
achievable edge clears it.

Three things are computed:

**The subscription hurdle.** The return needed purely to cover the data bill,
before any profit. This is the number that decides whether the account is the
right size for the project, and it is brutal at four figures.

**The dollar value of what has actually been proven.** No return claim survived
nineteen trials, but a drawdown claim did: SMA200 cuts the worst case from -55%
to -25%. That is worth real money in a crash and the amount scales with
capital, so it belongs in the same table.

**The tax drag**, because the mandate names it and nothing has counted it. A
2-20 day hold produces short-term gains taxed as ordinary income, which is the
worst tax treatment available and is not optional at this horizon.
"""

from __future__ import annotations

import argparse

# Measured on this account; see the research ledger.
ROUND_TRIP_BPS = 21.6
ACCOUNT_TOTAL = 1500.0
ACCOUNT_EQUITY = 1100.0

# Proven: SMA200 cuts maximum drawdown from -55.19% to -24.54%.
SPY_MAX_DD = 0.5519
RULE_MAX_DD = 0.2454

CAPITAL_LEVELS = (1_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 1_000_000)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-cost",
        type=float,
        default=600.0,
        help=(
            "Annual data subscription in dollars. The repo does not record the "
            "actual figure, so this is a placeholder at Tiingo Power public list "
            "price. Set it to the real number."
        ),
    )
    ap.add_argument("--tax-rate", type=float, default=0.30,
                    help="marginal rate on short-term gains")
    ap.add_argument("--turnover", type=float, default=1.0,
                    help="round trips per year; SMA200 measured 0.64")
    args = ap.parse_args()

    print("COST STRUCTURE")
    print(f"  trading      {ROUND_TRIP_BPS}bps per round trip, PROPORTIONAL to capital")
    print(f"  data         ${args.data_cost:,.0f}/yr, FIXED regardless of capital")
    print(f"  tax          {args.tax_rate:.0%} on gains, proportional, and unavoidable")
    print("               at a 2-20 day horizon -- everything is short-term")
    print(f"  turnover     {args.turnover:.2f} round trips/yr assumed"
          f" (SMA200 measured 0.64)\n")

    cost_drag = args.turnover * ROUND_TRIP_BPS / 10000.0
    print(f"  trading drag {cost_drag:.2%}/yr at that turnover\n")

    # -- 1. the hurdle the subscription alone imposes ---------------------
    print("=" * 78)
    print("1. RETURN NEEDED JUST TO COVER THE DATA BILL")
    print("=" * 78)
    print(f"  {'capital':>12} {'gross return needed':>22} {'verdict':>28}")
    for capital in CAPITAL_LEVELS:
        needed = args.data_cost / capital + cost_drag
        pretax = needed / (1 - args.tax_rate)
        verdict = (
            "impossible" if pretax > 0.30
            else "implausible" if pretax > 0.15
            else "demanding" if pretax > 0.08
            else "achievable"
        )
        marker = " <- this account" if capital == 1_500 else ""
        print(f"  {'$' + format(capital, ','):>12} {pretax:>21.1%} {verdict:>28}{marker}")

    print(
        "\n  Read the top row carefully. To cover data and costs alone this"
        "\n  account must earn more per year than the S&P has averaged, before"
        "\n  a single dollar of profit."
    )

    # -- 2. what a real edge is worth in dollars ---------------------------
    print("\n" + "=" * 78)
    print("2. NET PROFIT AFTER DATA, COSTS AND TAX, BY EDGE AND CAPITAL")
    print("=" * 78)
    edges = (0.01, 0.02, 0.04)
    print(f"  {'capital':>12}" + "".join(f"{f'+{e:.0%}/yr edge':>18}" for e in edges))
    for capital in CAPITAL_LEVELS:
        cells = []
        for edge in edges:
            gross = capital * (edge - cost_drag)
            net = gross * (1 - args.tax_rate) - args.data_cost
            cells.append(f"{'$' + format(net, ',.0f'):>18}")
        marker = "  <- this account" if capital == 1_500 else ""
        print(f"  {'$' + format(capital, ','):>12}" + "".join(cells) + marker)

    print(
        "\n  The 4% column is the only one this project could ever prove -- it is"
        "\n  the measured detection floor. The 1% and 2% columns are the sizes an"
        "\n  edge realistically is, and they are invisible to the test."
    )

    # -- 3. the claim that actually survived -------------------------------
    print("\n" + "=" * 78)
    print("3. WHAT THE ONE PROVEN CLAIM IS WORTH")
    print("=" * 78)
    print(
        f"  SMA200 cuts the worst drawdown from {SPY_MAX_DD:.0%} to {RULE_MAX_DD:.0%}."
        "\n  It makes no money. It changes what a crash costs.\n"
    )
    print(f"  {'capital':>12} {'loss holding SPY':>20} {'loss with the rule':>20} {'saved':>14}")
    for capital in CAPITAL_LEVELS:
        spy_loss = capital * SPY_MAX_DD
        rule_loss = capital * RULE_MAX_DD
        marker = "  <-" if capital == 1_500 else ""
        print(
            f"  {'$' + format(capital, ','):>12}"
            f" {'$' + format(spy_loss, ',.0f'):>20}"
            f" {'$' + format(rule_loss, ',.0f'):>20}"
            f" {'$' + format(spy_loss - rule_loss, ',.0f'):>14}{marker}"
        )

    # -- 4. the break-even ---------------------------------------------------
    print("\n" + "=" * 78)
    print("4. BREAK-EVEN CAPITAL")
    print("=" * 78)
    for edge in (0.01, 0.02, 0.04, 0.08):
        net_rate = (edge - cost_drag) * (1 - args.tax_rate)
        if net_rate <= 0:
            print(f"  a {edge:.0%}/yr edge never breaks even -- costs exceed it")
            continue
        breakeven = args.data_cost / net_rate
        multiple = breakeven / ACCOUNT_TOTAL
        print(
            f"  a {edge:>2.0%}/yr edge breaks even at ${breakeven:>10,.0f}"
            f"   ({multiple:>5.0f}x this account)"
        )

    print(
        f"\n  This account holds ${ACCOUNT_TOTAL:,.2f}, of which ${ACCOUNT_EQUITY:,.2f}"
        " is invested."
        "\n\n  The conclusion is arithmetic rather than judgement: at four figures,"
        "\n  a fixed data cost swamps any proportional edge that could plausibly"
        "\n  exist, and the only outcome that scales usefully at this size is the"
        "\n  drawdown reduction -- which is worth a few hundred dollars in a crash"
        "\n  and nothing at all in a normal year."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
