# RUNBOOK.md

Operator procedures for JARVIS.

> **Staleness note (audit 2026-12-13).** Written 2026-09. Where it names Tiingo Power or the
> Webull paper book it is out of date: see `docs/SYSTEM_MAP.md` section 6 and `CLAUDE.md`,
> "Data stack". The account in section 4 is the agentic account, which `CLAUDE.md` records as
> empty; the real money is in a read-only account. Procedures that were not re-run in this audit
> are UNVERIFIED.

---

## 1. First-time setup — populating credentials

The credentials are already acquired. They go in a local file, never into a
chat, a commit, or a screenshot.

**Path:** `C:\Users\you\jarvis\.env`

Create it from the template:

```powershell
cd C:\Users\you\jarvis
Copy-Item .env.example .env
notepad .env
```

Fill in exactly these five values:

```ini
TIINGO_API_TOKEN=<your Tiingo token; free tier, the paid Power plan was cancelled>
FRED_API_KEY=<your FRED key>
FINNHUB_API_KEY=<your Finnhub key>
MARKETAUX_API_TOKEN=<your Marketaux token>
SEC_USER_AGENT=Your Name your.email@example.com
```

`SEC_USER_AGENT` must contain a real contact email — the SEC fair-access policy
requires it and rejects requests without it. JARVIS validates the format and
will refuse a value with no `@`.

**Leave the autonomy block exactly as shipped:**

```ini
AUTONOMOUS_TRADING_ENABLED=false
LIVE_CAPITAL_LIMIT_USD=
ROBINHOOD_ACCOUNT_NUMBER=
```

`.env` is git-ignored. Verify with `git status` — it must not appear.

### Validate

```powershell
cd C:\Users\you\jarvis
.\jarvis.cmd health
```

> **Windows note.** Do not use `.\.venv\Scripts\Activate.ps1`. Windows ships
> with the PowerShell execution policy set to Restricted, so activation is
> refused -- and it fails in a way that leaves `python` resolving to the Windows
> Store stub, which has none of the dependencies installed. The error you get is
> a confusing `ModuleNotFoundError: No module named 'pydantic'` rather than
> anything about policy.
>
> Use `.\jarvis.cmd` (a batch file, not subject to the policy) or call the
> interpreter directly with `.\.venv\Scripts\python.exe -m jarvis.cli.main`.
> Both are exactly equivalent to activating first.


**Success looks like** each configured provider showing `CONNECTED` with a
latency, e.g.:

```
TIINGO        CONNECTED       [180ms]  You successfully sent a request
FRED          CONNECTED       [95ms]   10-Year Treasury Constant Maturity Rate
FINNHUB       CONNECTED       [140ms]  quote endpoint entitled
MARKETAUX     CONNECTED       [220ms]  news reachable (found=...)
SEC EDGAR     CONNECTED       [310ms]  submissions reachable (Apple Inc.)
GDELT         CONNECTED       [24000ms] doc api reachable (1 article sample)
```

Failure modes and meanings:

| Status | Meaning | Action |
|---|---|---|
| `MISSING` | no credential in `.env` | add the value; check spelling of the variable |
| `AUTH_REQUIRED` | credential rejected (401/403) | regenerate the key at the provider |
| `DEGRADED` | reachable but rate-limited or not entitled | check plan entitlement |
| `FAILED` | network or bad response | retry; GDELT failing intermittently is expected |

GDELT is slow (20–35s) and intermittently refuses connections. That is normal
and does not indicate a problem with JARVIS.

---

## 2. Daily operation

```powershell
cd C:\Users\you\jarvis

.\jarvis.cmd status              # autonomy, risk state, breakers
.\jarvis.cmd health              # provider health
.\jarvis.cmd broker status       # broker authorization state
.\.venv\Scripts\python.exe -m pytest -q   # green before any change ships
```

---

## 2a. APEX: the conviction scan

```powershell
.\jarvis.cmd apex                       # today's ranking
.\jarvis.cmd apex --explain RKLB        # the full decomposed scorecard for one name
.\jarvis.cmd apex --floor 0.65 --top 30 # widen it
.\jarvis.cmd apex --no-share-check      # skip the share-count check (offline)
```

`apex` reads whatever the scan reads and prints the same digest. It deliberately
does **not** save scan state: looking at a ranking by hand must not consume a
transition, or the next scheduled run goes quiet about exactly the names you
just looked at.

The first line of the output names which fundamentals file was read. There are
two, and they differ in breadth by more than ten times, so check it before
reading anything into a ranking:

    source: snapshot (apex_snapshot.parquet), 1,974 symbols      <- current
    source: research panel (fundamental_panel.parquet), 162      <- fallback

### Reading the output

- **conviction** is a ranking of evidence. It is NOT an expected return and is
  not calibrated. Every render says so; the disclaimer is not boilerplate.
- **coverage** is the share of scorecard weight actually evidenced. A name at
  62% had its market-cap ratios discarded -- usually a foreign filer. Its
  composite is shrunk toward neutral to keep it comparable, and `--explain`
  shows both the shrunk and observed numbers.
- **share count disagrees with the listed security** means that name's market
  cap is wrong and every market-cap ratio with it. The scan divides filing
  figures by `price * shares`, and the share count is the filer's cover page --
  which for an Up-C or multi-class structure counts one class while the price is
  per share of that class and the earnings are consolidated. **Skip the name.**
  Measured 2026-09-19: IBKR's market cap reads $39.7B against a true $153.8B, so
  its E/P, S/P, B/M and OCF/P are each 3.8x too generous. EE, KNTK and HG carry
  the same fault. Neither the currency guard nor the ADR flag catches it,
  because these are US filers reporting USD.

  The check is not a correction, deliberately: fixing it needs to know which
  share class the earnings belong to, which a share count cannot say. It flags
  and leaves the number alone.

- **share count unverified for N of M surfaced names** means the check could not
  run -- no credential, a provider outage, or a name the profile source does not
  cover. **Unverified is not a pass.** Those names' market-cap ratios are simply
  unchecked, and the line appears precisely so that silence is never mistaken
  for a clean bill. It costs ~25 API calls per scan; only the shortlist is
  checked, never the full 2,250-name universe.

- **UNSEEN, first reading** is not a buy signal. It means there is no previous
  reading to compare against, so a fundamentals file arriving looks identical to
  the market repricing.
- **the scorecard changed** means a weight or threshold was edited, every name
  moved at once, and the baseline was reset. Nothing happened in the market.
- **NEW above the floor** is announced once, not continuously. A name is
  announced when it clears the floor by `ALERT_BAND` (0.72 + 0.02) and cannot
  be announced again until it has dropped below 0.70. In between it stays in
  the ranked shortlist and simply does not push.

  So **being in the top of the list is not the same as having been announced**,
  and silence about a name you can see in the digest is the intended behaviour,
  not a missed alert. Measured over 90 trading days of real prices: without the
  band, 26 names produce 156 floor crossings and about 0.9 pushes a trading
  day, and the names crossing most often are the ones that moved least.

  To be re-told about a name you have already been told about, delete its entry
  from `alerted` in `data/live/apex_scan_state.json` -- editing that list is
  safe, it only affects what pushes. Deleting the whole file resets every
  baseline and costs one noisy run.

### What runs on its own

| job | when | what |
|---|---|---|
| `overnight_bars` | +30m after close | fetch new symbols AND refresh held ones |
| `apex_snapshot` | +75m after close | rebuild fundamentals off the fresh bars |
| `apex_scan` | every 30m | rank, diff against last run, notify on change |

The ordering matters: the snapshot prices every name at its last close, so
rebuilding it before the bar refresh prices the universe on the previous
session. All of it runs inside the existing "JARVIS monitor" task. **Do not
re-run `scripts\install_scheduled_task.ps1`** -- the task is registered, and
re-running it resets `data/live/scheduler_state.json` timing, which is what
keeps the event collector inside its API budget.

None of this invokes a language model, which is why 48 scans a day cost nothing.

### Turning on alerts

The scan runs and stays silent until these are set in `.env` (see
`.env.example`). Nothing fails without them.

- `APEX_NTFY_TOPIC` -- free push to a phone. Install the ntfy app, subscribe to
  a topic, put the topic here. **The topic name is the credential**: anyone who
  knows it can read and publish. Make it long and unguessable.
- `APEX_EMAIL_TO` + `APEX_SMTP_PASSWORD` -- the full digest by email. Any
  address, Outlook included. Gmail as sender needs an app password.

Carrier email-to-SMS gateways (`5551234567@vtext.com`) work through the email
path but carriers filter and drop them silently. Use ntfy for a phone alert you
can rely on.

### If a rebuild keeps getting killed

`build_apex_snapshot.py` checkpoints every 250 companies and resumes
automatically. A kill costs the chunk in flight, not the run. Three files sit
beside the output while a build is in progress:

    apex_snapshot.checkpoint.parquet      rows built so far
    apex_snapshot.checkpoint.processed    every CIK visited, including skips
    apex_snapshot.checkpoint.meta         which build these belong to

Just run the same command again -- it prints `resuming: N companies already
done`. All three are deleted when the build completes.

**You usually do not need to do this.** The scheduled `apex_snapshot` job resumes
on its own: a killed job never records a success, so `AfterClose` still sees it
as due and the next five-minute tick picks it up from the checkpoint. A build
that cannot finish in one run finishes across several.

The checkpoint refuses to resume into the wrong build -- a different as-of date
or a different CIK count starts clean -- because merging two builds into one
file is worse than losing the work.

On this machine (7.9GB, routinely 11GB committed) a full rebuild has been killed
seven times. That is environmental, not a fault in the build, and it is why the
resume exists.

### Rebuilding by hand

```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\python.exe -u scripts\build_apex_snapshot.py          # ~15 min
.\.venv\Scripts\python.exe -u scripts\fetch_filer_meta.py             # ~30 s, one call
.\.venv\Scripts\python.exe -u scripts\backfill_bars.py --refresh `
    --universe data\reference\liquid_universe\2026-06-30.parquet
```

`fetch_filer_meta.py` is what closes the FX trap -- it fetches the reporting
currency and ADR flag for every ticker in one request. Re-run it when the
universe grows. Without it the scorecard falls back to a plausibility heuristic
that cannot see a foreign filer whose ratios look ordinary.

---

## 3. Kill switch

Three independent stops exist. Any one of them blocks new risk.

**Immediate stop (CLI):**

```powershell
.\jarvis.cmd stop-trading --reason "why you are stopping"
```

This blocks all new entries and persists to
`data/live/risk_state.json`, so it survives a restart or a crash loop.

**What a halt does and does not do:**

- Blocks new entries. ✔
- Keeps monitoring existing positions. ✔
- **Leaves exits permitted** — a halt that trapped the portfolio would be worse
  than no halt. ✔
- Does **not** liquidate anything. Forced liquidation is a separate, tested
  policy that does not exist yet.
- Does **not** cancel protective stop orders. Removing protection during a shock
  is the opposite of risk management.

**Resume (operator only):**

```powershell
.\jarvis.cmd resume-trading
```

This lifts only a *manual* halt. Automatic circuit breakers remain in force and
are reported; time-based ones (daily/weekly loss) expire on their own schedule,
while integrity breakers (reconciliation failure, state corruption) require an
operator reset.

**Hard stop:** set `AUTONOMOUS_TRADING_ENABLED=false` in `.env` and restart.
This drops the system to SHADOW regardless of everything else.

---

## 3a. Connecting the broker (read-only)

JARVIS authenticates as its own OAuth client. **You authorize once, in a
browser, on Robinhood's own site.** JARVIS never sees your password, PIN, or MFA
code, and tokens are stored in the Windows Credential Manager rather than in
this repository.

```powershell
cd C:\Users\you\jarvis
.\jarvis.cmd broker authorize     # one-time; opens your browser
.\jarvis.cmd broker test          # lists tools and accounts, read-only
.\jarvis.cmd broker status        # authorization state
.\jarvis.cmd broker logout        # delete stored tokens
```

**Authorizing is not enabling trading.** `AUTONOMOUS_TRADING_ENABLED` stays
false, the capital limit stays unset, and no execution engine exists yet. This
establishes the read connection only.

If `broker authorize` reports that port 8765 is in use, close whatever is
holding it; the loopback callback needs that port for a few seconds.

---

## 4. Enabling live autonomous trading — do not do this yet

Prerequisites, all of which are currently unmet:

1. ~~D-007 resolved (the broker bridge)~~ — done 2026-09-02, see `DECISIONS.md`.
2. Execution engine implemented, with broker reconciliation.
3. At least one strategy validated out-of-sample and shadow-traded.
4. Kill switches and circuit breakers exercised under test.
5. Full `pytest` green.

Then, and only then, edit `.env`:

```ini
AUTONOMOUS_TRADING_ENABLED=true
LIVE_CAPITAL_LIMIT_USD=250          # start far below account value
ROBINHOOD_ACCOUNT_NUMBER=000000002  # the agentic account, nothing else
```

Confirm with `.\jarvis.cmd status` -- it must report `trading_mode  live` and
no autonomy blockers.

**Start small.** The capital limit is the one number that bounds every mistake
JARVIS can make. It binds independently of broker buying power.

---

## 5. Incident response

**Unexpected position appears.** JARVIS never assumes ownership of positions or
orders. Check `placed_agent` — `agentic` is JARVIS, `user` is you. Reconcile
before acting; never cancel an order JARVIS did not place without deciding to.

**Broker disconnect / auth expired.** Trip the breaker, stop new risk, keep
monitoring. JARVIS refreshes its own token automatically; if the refresh
itself fails, re-run `.\jarvis.cmd broker authorize`.

**Repeated provider failure.** Health check shows consecutive errors. Data
freshness gates will reject trades on their own; this is working as intended.

**State file corrupted.** `RiskState.load()` fails safe: it returns a state with
`STATE_INTEGRITY_UNCERTAIN` tripped, which blocks new risk until an operator
resets it.

**Suspected runaway behaviour.** `stop-trading` first, diagnose second.

---

## 6. Maintenance

- `.\.venv\Scripts\python.exe -m pytest -q` before every commit.
- Update `PROJECT_STATE.md` at the end of every substantial session.
- Append to `DECISIONS.md` when an architectural choice is made.
- Never commit `.env`, tokens, or large datasets. `.gitignore` covers these;
  verify with `git status` anyway.
