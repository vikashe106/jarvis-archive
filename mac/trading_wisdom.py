"""
Trading wisdom: a knowledge bank distilled from three classic trading books,
each lesson labelled with what Jarvis's own evidence says about it.

Sources (lessons are paraphrased, not quoted):
  ZONE    Mark Douglas, *Trading in the Zone* (2000): trading psychology.
  WIZARDS Jack Schwager, *Market Wizards* (1989): interviews with top traders.
  MURPHY  John J. Murphy, *Technical Analysis of the Financial Markets* (1999).

Why every lesson carries an evidence label
------------------------------------------
A book's authority is not evidence. Jarvis has already tested many of the
claims these books make (the research gate, research queue and verdict
ledger), and some of them failed. So each lesson says which kind of
knowledge it is:

  rule          A process or risk rule. It needs no alpha evidence: it is the
                arithmetic of survival (sizing, stops, planning). Jarvis
                enforces these in conviction_check.
  tested_failed Jarvis tested a version of this claim and it failed the gate.
  tested_mixed  Some support, but regime-dependent or not adopted.
  untested      A hypothesis. Belongs in the research queue, not in a trade.
  contradicted  Jarvis's own maths contradicts the book's specific claim.
  context       Framing that helps you understand markets. Not a signal.

Only "rule" lessons are allowed to block a trade. Nothing here can make a
trade bigger: conviction can only shrink or veto a position.

Run `python trading_wisdom.py` to print the bank, `python trading_wisdom.py
risk` for one theme, or `python trading_wisdom.py --search stop`.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass

EVIDENCE_LABELS = {
    "rule": "Process/risk rule: enforced, no alpha claim",
    "tested_failed": "Jarvis tested it: failed the gate",
    "tested_mixed": "Jarvis tested it: mixed / not adopted",
    "untested": "Hypothesis: research queue, not a trade reason",
    "contradicted": "Jarvis's own maths contradicts the book's claim",
    "context": "Understanding only: not a signal",
}

THEMES = {
    "uncertainty": "Uncertainty and thinking in probabilities",
    "risk": "Risk, sizing and survival",
    "process": "Discipline, planning and execution",
    "psychology": "The trader's own mind",
    "structure": "How markets move: trend, confirmation, crowd",
    "evidence": "What counts as knowing something",
}

SOURCES = {
    "ZONE": "Douglas, Trading in the Zone (2000)",
    "WIZARDS": "Schwager, Market Wizards (1989)",
    "MURPHY": "Murphy, Technical Analysis of the Financial Markets (1999)",
}


@dataclass(frozen=True)
class Lesson:
    id: str
    title: str
    source: str            # key of SOURCES
    where: str             # chapter or interviewee
    theme: str             # key of THEMES
    principle: str         # the lesson, in Jarvis's words
    why: str               # the mechanism: why it should be true
    jarvis: str            # how Jarvis applies it (or why it does not)
    evidence: str          # key of EVIDENCE_LABELS
    evidence_note: str = ""

    def __post_init__(self):
        if self.evidence not in EVIDENCE_LABELS:
            raise ValueError(f"{self.id}: unknown evidence label {self.evidence}")
        if self.theme not in THEMES:
            raise ValueError(f"{self.id}: unknown theme {self.theme}")
        if self.source not in SOURCES:
            raise ValueError(f"{self.id}: unknown source {self.source}")


LESSONS: tuple[Lesson, ...] = (
    # ------------------------------------------------------------------ ZONE
    Lesson(
        "zone_anything_can_happen", "Anything can happen on any one trade",
        "ZONE", "ch. 6", "uncertainty",
        "No analysis can know the outcome of a single trade. Every participant "
        "who might buy or sell is an unknown variable, and one large order can "
        "override any pattern.",
        "Price is the net imbalance between traders who think it is too low and "
        "too high, plus everyone waiting on the sidelines. You cannot see who is "
        "about to act.",
        "Every proposal carries a stop and a written invalidation before entry. "
        "The conviction check fails a trade with neither.",
        "rule"),
    Lesson(
        "zone_random_distribution", "Wins and losses arrive in random order",
        "ZONE", "ch. 7-8 (five fundamental truths)", "uncertainty",
        "Even a real edge produces streaks. The order of wins and losses is "
        "random, so a run of losses says little about the method by itself.",
        "Each trade is close to an independent draw. Long runs are guaranteed "
        "to appear in a long enough sequence, even at a good win rate.",
        "Before each trade the conviction check prints the probability of a "
        "5-loss streak in your next 20 trades at your assumed win rate, so the "
        "streak is expected rather than a shock.",
        "rule", "Pure probability: computed by losing_streak_probability()."),
    Lesson(
        "zone_edge_is_probability", "An edge is a probability, not a prediction",
        "ZONE", "ch. 7", "evidence",
        "An edge only means one outcome is somewhat more likely than another. "
        "It shows up over many trades, never in one.",
        "The casino analogy: a small, fixed advantage becomes reliable only over "
        "a large number of independent hands.",
        "Signals are judged on samples by research_governance, never on a trade "
        "you remember. A single winner or loser changes nothing in the ledger.",
        "rule"),
    Lesson(
        "zone_predefine_risk", "Decide what proves you wrong before entering",
        "ZONE", "ch. 7, principle 2", "risk",
        "Before entering, define what the market must do to show the idea isn't "
        "working, and where you will get out.",
        "Traders skip this because they have convinced themselves they are right, "
        "and gathering contrary evidence threatens that belief. The skip is "
        "where most large losses start.",
        "conviction_check fails any trade without a stop or without a written "
        "invalidation.",
        "rule"),
    Lesson(
        "zone_accept_the_risk", "A stop is not the same as accepting the risk",
        "ZONE", "ch. 7 (the CTA who bailed at break-even)", "psychology",
        "Placing a stop while privately believing it will never be hit is not "
        "accepting risk. It shows up as bailing out early or moving the stop.",
        "If the loss isn't accepted in advance, the mind treats the trade going "
        "against you as a threat and starts filtering out information.",
        "The check states the dollar loss at the stop and asks you to write the "
        "invalidation in your own words. If you can't, the risk isn't accepted.",
        "rule"),
    Lesson(
        "zone_consistency_take_every_edge", "Take every edge, don't cherry-pick",
        "ZONE", "ch. 7 and 11", "process",
        "Taking only the setups that 'feel' right turns a system into "
        "discretion, and the results stop measuring the system.",
        "If you pick which edges to act on, your record measures your picking, "
        "not the edge.",
        "Partly adopted. Jarvis has no adopted signal, so 'take every edge' "
        "would mean taking every signal of an unproven system. What carries "
        "over is the measurement point: log every PROPOSE setup, taken or not, "
        "so the record can be evaluated honestly.",
        "contradicted",
        "Consistency matters for measurement now. It matters for profit only "
        "once a signal passes the gate."),
    Lesson(
        "zone_pay_yourself", "Take profits by a plan, not a feeling",
        "ZONE", "ch. 7 and 11, principle 5", "process",
        "Decide before entry how you will take profits: targets, scale-outs or a "
        "trailing rule.",
        "Unplanned exits get driven by fear of giving back gains or by greed. "
        "Both are inconsistent.",
        "Proposals carry target1, target2 and a trailing-stop rule. The check "
        "fails a plan without a target or trailing rule.",
        "rule"),
    Lesson(
        "zone_monitor_your_errors", "Watch your own susceptibility to errors",
        "ZONE", "ch. 11, principle 6", "psychology",
        "Your state matters: after a big win (euphoria) or a loss (fear, "
        "revenge), or when bored or chasing a tip, you are prone to mistakes.",
        "Emotional states change which market information you even perceive.",
        "The check asks you to name your state. Revenge, FOMO, tips and "
        "euphoria fail the trade. Fear, boredom and fatigue warn.",
        "rule"),
    Lesson(
        "zone_sample_of_twenty", "Judge an edge on a sample of 20 trades",
        "ZONE", "ch. 11 (trade like a casino)", "evidence",
        "Douglas suggests running a fixed set of rules for at least 20 trades "
        "before judging it.",
        "Long enough to give the rules a fair test, short enough to catch decay.",
        "Kept as a discipline audit only. Twenty trades can show whether you "
        "followed the rules, not whether the rules have an edge.",
        "contradicted",
        "At n=20 and a true 50% win rate, the 95% Wilson interval spans about "
        "30% to 70%. Jarvis's detection floor needs far larger samples. See "
        "win_rate_interval()."),
    Lesson(
        "zone_analysis_is_not_trading", "Good analysis is not good trading",
        "ZONE", "ch. 1 and 6", "psychology",
        "Many traders over-invest in analysis because it feels like certainty. "
        "Consistency comes from execution and risk handling.",
        "Analysis can't remove the unknown participants. Searching for "
        "certainty delays exits and inflates size.",
        "The daily memo separates what the analysis says from what is at risk, "
        "and every memo carries the no-proven-edge caveat.",
        "context"),
    Lesson(
        "zone_make_your_own_rules", "Markets impose no limits, so you must",
        "ZONE", "ch. 2", "process",
        "Markets have no beginning, middle or end and no one stops you from "
        "overtrading. Intermittent random rewards are habit-forming.",
        "Without external structure, behaviour drifts toward whatever was "
        "rewarded last.",
        "Jarvis's structure: swing profiles (risk caps), the circuit breaker, "
        "the open-risk budget and the human approval gate.",
        "rule"),
    Lesson(
        "zone_price_is_beliefs", "Price is a tally of beliefs",
        "ZONE", "ch. 6", "structure",
        "Every price move is the balance between traders who think the price "
        "is low and those who think it is high, plus those waiting.",
        "Patterns repeat because people behave similarly in similar situations, "
        "but the crowd is never exactly the same twice.",
        "Context for reading any chart: a pattern is a summary of past "
        "participants, not a law.",
        "context"),
    # --------------------------------------------------------------- WIZARDS
    Lesson(
        "wiz_one_percent_risk", "Risk about 1% of equity per trade",
        "WIZARDS", "Larry Hite; Bruce Kovner", "risk",
        "Hite's first rule is to never risk more than 1% of total equity on a "
        "trade, which leaves him indifferent to any single trade. Kovner aims "
        "for under 1% as well.",
        "Small, constant risk keeps a long losing streak survivable and "
        "removes the pressure that makes people abandon their rules.",
        "conviction_check passes at 1% of bankroll or less and warns above it. "
        "Jarvis profiles range from 0.25% to 2%, and up to 4% in the sandbox.",
        "rule",
        "At 1% risk, 10 straight losses cost about 9.6%. At 4% they cost about "
        "33.5%."),
    Lesson(
        "wiz_risk_sets_volatility", "Your risk level is your volatility",
        "WIZARDS", "Larry Hite, quoting Ed Seykota", "risk",
        "You can risk 1%, 5% or 10% per trade, but the more you risk, the "
        "more volatile your results become. Pick the level on purpose.",
        "Variance of outcomes scales with bet size whatever the edge.",
        "The profile choice is this decision. Jarvis never raises it "
        "automatically.",
        "rule"),
    Lesson(
        "wiz_portfolio_correlation", "Correlated positions are one bet",
        "WIZARDS", "Bruce Kovner", "risk",
        "Kovner checks the correlation of his positions daily and evaluates "
        "risk across the portfolio, not trade by trade.",
        "Five positions in one sector move together. Their risk adds up and "
        "doesn't diversify away.",
        "open_risk aggregates correlated risk. conviction_check warns when one "
        "sector would exceed 40% of the book (the first live memo found 81% "
        "in semiconductors).",
        "rule"),
    Lesson(
        "wiz_meaningful_stop", "Put the stop where the idea is wrong, then size to it",
        "WIZARDS", "Bruce Kovner", "risk",
        "Place the stop at a level that would prove the trade wrong, even if "
        "it's wide, and trade fewer shares. Don't use a tight dollar stop "
        "that sits inside normal noise.",
        "A stop inside the noise turns random wiggles into losses. A stop at a "
        "meaningful level only triggers when the reason for the trade is gone.",
        "Already how Jarvis sizes: ATR and structure stop first, then shares = "
        "allowed $ risk / distance to stop.",
        "rule"),
    Lesson(
        "wiz_cut_back_when_losing", "Shrink or stop during a losing streak",
        "WIZARDS", "Michael Marcus", "psychology",
        "Marcus learned to cut back quickly, sometimes stopping for weeks, "
        "when losing, because losing feeds on itself psychologically.",
        "A losing streak damages judgement, and it is also weak evidence that "
        "conditions have changed.",
        "The circuit breaker pauses trading after loss limits. conviction_check "
        "warns after three straight losses. See murphy_size_after_streaks for "
        "the opposing view and how Jarvis resolves it.",
        "rule"),
    Lesson(
        "wiz_variant_perception", "Know what you see that the market doesn't",
        "WIZARDS", "Michael Steinhardt", "evidence",
        "Steinhardt's core idea is a view that differs from consensus, held "
        "until it no longer differs.",
        "If your view is the consensus, it is already in the price and there "
        "is nothing to capture.",
        "conviction_check asks for your variant view and warns when it's "
        "blank. In liquid large caps the consensus is usually right, so a "
        "variant view needs a reason you could know better.",
        "context"),
    Lesson(
        "wiz_independence", "Act independently of the crowd",
        "WIZARDS", "Final Word, common trait 7", "psychology",
        "Many interviewees stressed independent judgement and not following "
        "tips, the media or the herd.",
        "Crowded trades are priced in, and crowds unwind together.",
        "Tips fail the emotional-state check. Social sentiment is context only.",
        "context"),
    Lesson(
        "wiz_patience", "Wait for the right opportunity",
        "WIZARDS", "Final Word, trait 6; Gary Bielfeldt", "process",
        "Top traders wait for setups that fit their method, and they think a "
        "trade through, with plans for different outcomes, before entering.",
        "A plan made in advance isn't swayed by every news item that moves "
        "the price after entry.",
        "WATCH verdicts, wait conditions and partial-deploy memos. Cash is a "
        "legitimate position. The check warns if the plan wasn't made before "
        "the open.",
        "rule"),
    Lesson(
        "wiz_losing_is_part", "Losing is part of the game",
        "WIZARDS", "Final Word, trait 8", "psychology",
        "Every top trader expects losses and treats them as a cost of doing "
        "business, not a verdict on themselves.",
        "Treating a loss as personal failure leads to holding losers and "
        "revenge trading.",
        "The conviction journal grades the process, not the P&L, so a single "
        "loss never triggers a rule change.",
        "rule"),
    Lesson(
        "wiz_no_holy_grail", "There is no single right method",
        "WIZARDS", "Final Word", "evidence",
        "Interviewees span purely technical to purely fundamental and minutes "
        "to years. What they share is discipline, risk control and a method "
        "that fits them.",
        "Many methods can work. Mixing several inconsistently doesn't.",
        "Jarvis keeps one stack and one governance gate instead of chasing "
        "each book's favourite indicator.",
        "context"),
    Lesson(
        "wiz_survivorship", "Interviews of winners are a survivorship sample",
        "WIZARDS", "the book's design", "evidence",
        "Every trader interviewed had already won. For each wizard, many "
        "traders with the same habits and confidence failed and were never "
        "interviewed.",
        "Selecting on the outcome makes any shared trait look causal.",
        "Jarvis treats the wizards' habits (risk control, discipline) as "
        "necessary for survival, not sufficient for profit. Their entry "
        "methods are hypotheses, not evidence.",
        "context",
        "The same reason the insider study had to price delisted names."),
    Lesson(
        "wiz_news_reaction", "Watch how price reacts to news",
        "WIZARDS", "Bruce Kovner; Larry Hite", "structure",
        "Kovner trusts a breakout nobody can explain more than one the "
        "newspapers already reported. A market that doesn't respond to news "
        "that should move it is telling you something.",
        "News that is already priced in shouldn't move the market. An "
        "unexplained move may reflect information not yet public.",
        "Untested. The signal lab drafted the spec (SL-kovner-hite-news-"
        "reaction) but skipped it: Jarvis has no point-in-time EPS-surprise "
        "data. A related idea, post-earnings drift, failed the gate "
        "(p >= 0.24), so the prior is low.",
        "untested"),
    Lesson(
        "wiz_trade_leaders", "Buy leaders near highs, never average down",
        "WIZARDS", "William O'Neil; David Ryan", "structure",
        "O'Neil and Ryan buy strong stocks making new highs with rising "
        "earnings, and cut losers quickly instead of adding to them.",
        "Strength persists in the short run, and weak stocks are often cheap "
        "for a reason.",
        "Never-average-down is enforced (see murphy_pyramiding). Buying "
        "leaders is close to momentum, which Jarvis's research queue ranks "
        "poorly for single-stock entries.",
        "tested_mixed",
        "The technical-entry block was marked abandon-block by the research "
        "queue. The trailing stop helped 2018-22 but hurt 2022-26."),
    Lesson(
        "wiz_beliefs_and_rehearsal", "Your results reflect your beliefs and habits",
        "WIZARDS", "Van K. Tharp", "psychology",
        "Tharp's view: trading results track the trader's beliefs, state and "
        "preparation. Responsibility and mental rehearsal of bad outcomes "
        "help.",
        "Rehearsing the stop-out ahead of time makes it routine when it comes.",
        "The losing-streak odds and the dollar loss at the stop are shown "
        "before the trade, as the rehearsal.",
        "context"),
    # ---------------------------------------------------------------- MURPHY
    Lesson(
        "murphy_three_premises", "Technical analysis rests on three premises",
        "MURPHY", "ch. 1", "structure",
        "Price discounts everything, prices move in trends, and history "
        "repeats because human psychology doesn't change.",
        "If all information is in the price, the price series is the only "
        "input needed.",
        "Context with a caveat: 'discounts everything' is close to market "
        "efficiency, which implies past prices shouldn't predict future ones "
        "either. Jarvis tests each premise rather than assuming it.",
        "context"),
    Lesson(
        "murphy_trend_persists", "A trend in motion tends to continue",
        "MURPHY", "ch. 1 and 4", "structure",
        "The corollary of trending markets: an established trend is more "
        "likely to continue than reverse, so trade with it until it ends.",
        "Information diffuses slowly and herding extends moves.",
        "Partly supported. Time-series momentum is well documented in futures "
        "and indices. Jarvis's single-stock swing entries didn't pass, and "
        "its trailing stop was regime-dependent.",
        "tested_mixed"),
    Lesson(
        "murphy_long_to_short", "Work from the long term to the short term",
        "MURPHY", "ch. 16 rule 14; ch. 19 checklist", "process",
        "Start with the overall market and sectors, then monthly and weekly "
        "charts, then daily, and use the shortest charts only to fine-tune "
        "entries.",
        "Short-term patterns usually resolve in the direction of the larger "
        "trend.",
        "Jarvis's order is regime (market_bias), then sector, then stock. "
        "conviction_check warns on a long trade against a risk-off regime.",
        "rule"),
    Lesson(
        "murphy_trade_with_trend", "Trade with the intermediate trend; buy dips in uptrends",
        "MURPHY", "ch. 16 rules 1-2", "structure",
        "Trade in the direction of the intermediate trend. In uptrends, buy "
        "pullbacks rather than breakouts that are already extended.",
        "Entering on a pullback puts the stop closer and the reward-to-risk "
        "higher.",
        "The pullback part is enforced by the do-not-buy-above level and the "
        "LATE_CHASE and BAD_ENTRY verdicts, which the check turns into fails.",
        "rule"),
    Lesson(
        "murphy_confirmation", "Moves should confirm across averages and volume",
        "MURPHY", "ch. 2 (Dow theory); ch. 7; ch. 18", "structure",
        "The major averages should confirm each other. Volume should expand "
        "in the trend's direction, and breakouts should come on heavy volume. "
        "Breadth (Nasdaq, Russell 2000, advance-decline) should agree with "
        "the large caps.",
        "A move that few stocks or little volume join is a move few "
        "participants believe in.",
        "Signal lab, SL-murphy-breadth-confirmation (2026-12-10): days when "
        "SPY made a 20-day high while IWM's 20-day return was <= 0 did NOT "
        "reliably precede weaker SPY returns. Not used as a filter.",
        "tested_failed",
        "Discovery 2016-22: +74 bps at 20d in the predicted direction, but "
        "month-bootstrap CI [-41, +242], NW p 0.14, beats only 78% of placebo "
        "shifts, 17 episodes, halves -46 / +168. OOS 2023-25: +5 bps, p 0.49. "
        "Holm p 1.00 over 27 trials. Fails gate tests 1, 3 and 5. Volume "
        "confirmation was not tested."),
    Lesson(
        "murphy_contrary_extremes", "Sentiment extremes are warnings",
        "MURPHY", "ch. 10 (contrary opinion); ch. 16 rule 18", "structure",
        "When nearly everyone is bullish, few buyers are left. Be comfortable "
        "in the minority. Oscillators matter mainly at extremes and stay "
        "subordinate to the trend.",
        "Positioning is finite. Once everyone is in, the marginal buyer is "
        "gone.",
        "Untested. The signal lab drafted the AAII-extremes spec "
        "(SL-murphy-contrary-extremes) but it is blocked until the AAII "
        "history is downloaded with your approval. Stocktwits and put/call "
        "readings stay context only.",
        "untested",
        "Low power even with data: the draft's minimum detectable effect is "
        "about 290-850 bps over 20-60 days, because index-level extremes give "
        "few independent episodes."),
    Lesson(
        "murphy_trend_filter", "Trend systems only work when markets trend",
        "MURPHY", "ch. 15 (ADX/DMI)", "structure",
        "Wilder estimated markets trend only about 30% of the time. A rising "
        "ADX marks trending conditions, a falling ADX marks ranges, so use "
        "different tools for each.",
        "Trend-following loses small amounts repeatedly in ranges and makes it "
        "back in trends.",
        "Signal lab, SL-murphy-adx-trend-filter (2026-12-10): breakout entries "
        "with ADX(14) > 25 and rising did not beat entries with ADX < 20 "
        "after costs. ADX is not used as an entry gate.",
        "tested_failed",
        "Discovery 2016-22: trending minus ranging +23.5 bps net, CI [-78, "
        "+131], NW p 0.33, beats only 82% of label shuffles, halves +69 / "
        "-23. OOS 2023-25: -2.9 bps, wrong sign. Both arms lose to SPY after "
        "costs (-55 and -78 bps). Holm p 1.00 over 27 trials. The research "
        "queue's technical_entry block is now ABANDON (0 wins in 5; "
        "breakeven R >= 16x)."),
    Lesson(
        "murphy_three_elements", "What, when and how much",
        "MURPHY", "ch. 16", "risk",
        "Trading has three parts: forecasting (what to do), timing (when) and "
        "money management (how much). Money management is about survival, "
        "so a good trader lasts long enough to win.",
        "Even a correct forecast fails with bad timing or too much size.",
        "Jarvis keeps them as separate layers: research and signals, the swing "
        "entry, and risk-budget sizing. A veto from any layer blocks the trade.",
        "rule"),
    Lesson(
        "murphy_exposure_limits", "Cap exposure per position and per group",
        "MURPHY", "ch. 16 money-management guidelines", "risk",
        "Murphy's futures guidelines: keep about half of capital in reserve, "
        "10-15% per market, about 5% risk per market and 20-25% per "
        "correlated group.",
        "Reserves survive drawdowns, and group caps stop five versions of one "
        "bet.",
        "Jarvis analogues are max_position_pct, the 25% single-name cap, the "
        "sleeve cap and the sector-concentration warning. The futures "
        "numbers are looser than Jarvis's stock limits.",
        "rule"),
    Lesson(
        "murphy_reward_to_risk", "Aim for about 3:1 reward to risk",
        "MURPHY", "ch. 16", "risk",
        "Murphy cites 3:1 as a common yardstick and notes the best futures "
        "traders win only about 40% of trades. Big winners must pay for many "
        "small losers.",
        "With few winners, the average win has to be several times the "
        "average loss.",
        "The check passes at 3:1 or better, warns between the profile minimum "
        "and 3:1, and fails below the minimum. It also prints the break-even "
        "win rate, because reward to risk means nothing without the hit rate.",
        "rule",
        "Break-even win rate = (1 + cost in R) / (1 + R:R). At 3:1 with no "
        "cost that's 25%. A 3:1 target hit 20% of the time still loses."),
    Lesson(
        "murphy_pyramiding", "Add only to winners, in smaller layers",
        "MURPHY", "ch. 16 rule 10", "risk",
        "When adding, each layer is smaller than the last. Add only to "
        "winners, never to losers, and raise the stop to break-even.",
        "Averaging down raises exposure exactly when the evidence says you "
        "are wrong.",
        "conviction_check fails any add to a position trading below its "
        "average cost.",
        "rule"),
    Lesson(
        "murphy_size_after_streaks", "Don't size up after a winning streak",
        "MURPHY", "ch. 16 (after success and adversity)", "risk",
        "Murphy argues the worst time to increase size is after a winning "
        "streak, which is like buying an overbought market. He suggests "
        "adding after an equity dip instead.",
        "Equity curves mean-revert like prices if the edge is stable.",
        "Jarvis takes the first half and rejects the second. It warns against "
        "sizing up after three wins. It does not add after losses: with no "
        "adopted edge, adding after losses is a martingale. Marcus's "
        "cut-back rule wins.",
        "contradicted",
        "Adding after a dip assumes the edge is real and stable. That is "
        "exactly what Jarvis hasn't established."),
    Lesson(
        "murphy_close_losers_first", "Close losing positions before winning ones",
        "MURPHY", "ch. 16 rule 12", "process",
        "When cutting exposure, sell the losers first and let the winners run.",
        "Investors tend to do the opposite (the disposition effect, documented "
        "by Odean in 1998), banking small wins and riding losses.",
        "Guidance for rebalance memos, not yet enforced in code: when raising "
        "cash, trim positions whose thesis is broken first, not the winners.",
        "rule"),
    Lesson(
        "murphy_decide_away", "Decide when the market is closed",
        "MURPHY", "ch. 16 rule 13", "process",
        "Except for very short-term trading, make decisions away from the "
        "market, preferably when it is closed.",
        "Live prices pull you into reacting. A plan written in advance is "
        "made with a cooler head.",
        "Do the morning analysis pre-market and keep the 9:35 ET step to "
        "price checks. conviction_check warns when the plan wasn't written "
        "before the open.",
        "rule"),
    Lesson(
        "murphy_eight_questions", "The eight questions before any trade",
        "MURPHY", "ch. 19", "process",
        "After forming a view, ask: where is the trend heading over the next "
        "few months; buy or sell; how many units; how much will I risk if "
        "wrong; what is the profit objective; where do I enter; what order "
        "type; where is the protective stop?",
        "A checklist turns knowledge into the same behaviour every time.",
        "These map onto the proposal fields (direction, shares, "
        "max_dollar_risk, targets, entry zone, stop). The plan-complete check "
        "fails a proposal that leaves any of them blank.",
        "rule"),
    Lesson(
        "murphy_keep_it_simple", "Keep it simple",
        "MURPHY", "ch. 16 rule 20", "evidence",
        "More complicated isn't better.",
        "Every extra parameter is another chance to fit noise. Complexity "
        "inflates the number of hidden trials.",
        "Matches Jarvis's multiple-testing discipline: each added indicator "
        "is a trial counted against the Bonferroni budget.",
        "context"),
    Lesson(
        "murphy_technicals_and_fundamentals",
        "Fundamentals are the cause, price is the effect",
        "MURPHY", "ch. 1 and 19", "evidence",
        "Fundamental analysts study why markets move and technicians study "
        "how. Important moves have fundamental causes, and an unusual chart "
        "can alert a fundamental analyst to look closer.",
        "Charts summarise what participants are doing, often before the "
        "reason is public.",
        "evaluate_stock runs both: fundamentals, DCF, revisions and sector "
        "lenses next to the swing and regime layers.",
        "context"),
    Lesson(
        "murphy_ignore_the_media", "Don't take the financial media too seriously",
        "MURPHY", "ch. 16 rule 17", "psychology",
        "Conventional wisdom and headlines are usually already reflected in "
        "price.",
        "By the time a story is broadcast, the people who act on it have acted.",
        "News feeds are context only, with a source label and age. They are "
        "never a buy reason.",
        "context"),
)

_BY_ID = {lesson.id: lesson for lesson in LESSONS}
assert len(_BY_ID) == len(LESSONS), "duplicate lesson id"


def get(lesson_id: str) -> Lesson:
    return _BY_ID[lesson_id]


def by_theme(theme: str) -> list[Lesson]:
    return [lesson for lesson in LESSONS if lesson.theme == theme]


def by_evidence(label: str) -> list[Lesson]:
    return [lesson for lesson in LESSONS if lesson.evidence == label]


def search(text: str) -> list[Lesson]:
    t = text.lower()
    return [lesson for lesson in LESSONS
            if t in " ".join((lesson.title, lesson.principle, lesson.why,
                              lesson.jarvis, lesson.where)).lower()]


def research_hypotheses() -> list[Lesson]:
    """Book claims Jarvis could test next: feed these to the research queue."""
    return by_evidence("untested")


# --------------------------------------------------------------------------- #
# the probability the books ask you to internalise
# --------------------------------------------------------------------------- #
def losing_streak_probability(win_rate: float, n_trades: int, streak: int) -> float:
    """P(at least one run of `streak` consecutive losses in `n_trades`).

    Exact dynamic programme over the length of the current losing run, with
    trades treated as independent (Douglas's 'random distribution').
    """
    if not 0.0 <= win_rate <= 1.0:
        raise ValueError("win_rate must be in [0, 1]")
    if streak <= 0:
        return 1.0
    if streak > n_trades:
        return 0.0
    q = 1.0 - win_rate
    # state[k] = P(no streak yet and the current losing run has length k)
    state = [1.0] + [0.0] * (streak - 1)
    for _ in range(n_trades):
        nxt = [0.0] * streak
        nxt[0] = sum(state) * win_rate
        for k in range(streak - 1):
            nxt[k + 1] = state[k] * q
        state = nxt          # mass with run == streak is dropped (= hit)
    return 1.0 - sum(state)


def breakeven_win_rate(reward_to_risk: float, cost_r: float = 0.0) -> float:
    """Win rate at which a fixed R:R strategy breaks even.

    Expected R per trade = p*RR - (1-p) - cost_r = 0  =>  p = (1+cost_r)/(1+RR)
    """
    if reward_to_risk <= 0:
        raise ValueError("reward_to_risk must be positive")
    return (1.0 + cost_r) / (1.0 + reward_to_risk)


def win_rate_interval(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a win rate: how little 20 trades tell you."""
    if n <= 0:
        return (0.0, 1.0)
    p = wins / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def drawdown_after_losses(risk_fraction: float, losses: int) -> float:
    """Equity lost after `losses` straight stop-outs at a fixed risk fraction."""
    return 1.0 - (1.0 - risk_fraction) ** losses


# --------------------------------------------------------------------------- #
# printing
# --------------------------------------------------------------------------- #
def format_lesson(lesson: Lesson, verbose: bool = True) -> str:
    head = (f"[{lesson.evidence.upper():13s}] {lesson.title}   "
            f"({lesson.source}: {lesson.where})")
    if not verbose:
        return head
    lines = [head,
             f"    Lesson : {lesson.principle}",
             f"    Why    : {lesson.why}",
             f"    Jarvis : {lesson.jarvis}"]
    if lesson.evidence_note:
        lines.append(f"    Note   : {lesson.evidence_note}")
    return "\n".join(lines)


def format_bank(theme: str | None = None, verbose: bool = True) -> str:
    themes = [theme] if theme else list(THEMES)
    out = ["TRADING WISDOM — knowledge bank "
           f"({len(LESSONS)} lessons from {len(SOURCES)} books)",
           "Evidence labels: " + "; ".join(f"{k} = {v}"
                                           for k, v in EVIDENCE_LABELS.items()),
           ""]
    for th in themes:
        items = by_theme(th)
        if not items:
            continue
        out.append(f"== {THEMES[th]} ({len(items)}) ==")
        out += [format_lesson(lesson, verbose) + ("\n" if verbose else "")
                for lesson in items]
        out.append("")
    return "\n".join(out).rstrip() + "\n"


def main(argv: list[str]) -> int:
    if argv and argv[0] in ("-h", "--help"):
        print("Usage: trading_wisdom.py [THEME | --search TEXT | --hypotheses "
              "| --brief]")
        print("Themes: " + ", ".join(THEMES))
        return 0
    if argv and argv[0] == "--search":
        hits = search(" ".join(argv[1:]))
        print("\n\n".join(format_lesson(lesson) for lesson in hits)
              or "No lessons match.")
        return 0
    if argv and argv[0] == "--hypotheses":
        print("Book claims Jarvis has NOT tested (research-queue candidates):")
        for lesson in research_hypotheses():
            print("  - " + format_lesson(lesson, verbose=False))
        return 0
    if argv and argv[0] == "--brief":
        print(format_bank(verbose=False))
        return 0
    theme = argv[0] if argv else None
    if theme and theme not in THEMES:
        print(f"Unknown theme {theme!r}. Themes: {', '.join(THEMES)}")
        return 2
    print(format_bank(theme))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
