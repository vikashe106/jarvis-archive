# Cloud hosting plan: should the JARVIS web app leave the PC?

Decision document, written 2026-12-13. Research and writing only: nothing was
provisioned, no account was created, nothing was bought, and the running app was
not touched. Every price and limit carries its source and the date it was read,
or is marked UNVERIFIED. Figures measured on this PC are labelled "measured
2026-12-13".

**Short answer.** Stay on the PC for now, with Tailscale always on and the PC
set never to sleep. A cloud server removes "the PC must be on" and nothing else
that matters. It adds a monthly fee, puts the broker tokens and every API key on
a third party's disk, and breaks two things that work today: the Robinhood
connector inside the chat, and the Robinhood OAuth sign-in used by the app's own
real-money reads. If the PC being off becomes the real problem, the second-best
answer is a small always-on box at home (option B), not a VPS. Section 8 gives
the reasons and the conditions that would change this.

---

## 1. What the PC does today (inventory from the repo)

| # | Component | Where it is defined | What it needs from the machine |
|---|---|---|---|
| 1 | **Web server** `scripts/paper_live.py` on `127.0.0.1:8765` | `docs/WEB_APP.md`; started by the "JARVIS App" shortcut (`scripts/jarvis_app.pyw`), not by the disabled "JARVIS paper live" task | Python venv; binds loopback only; reached remotely through `tailscale serve` |
| 2 | **Server features** `scripts/web_features.py` | chat runner, market/macro/news views, screener, backtests, Controls actions, chat history | Same process as 1 |
| 3 | **Ask JARVIS agents**: headless Claude Code, `claude -p ... --permission-mode bypassPermissions --disallowedTools <8 Robinhood order tools>` | `web_features.py` `ChatRunner`, `BLOCKED_TOOLS`; the `jarvis-app-agents` worktree allows up to 3 at once (`JARVIS_CHAT_MAX_AGENTS`, default 3) | `claude` CLI signed in to the operator's claude.ai account; the project MCP server from `.mcp.json` (`jarvis/mcp_server.py`, read-only); the claude.ai connectors the account carries, **including `robinhood-trading`** |
| 4 | **"JARVIS monitor" task**: `scripts/run_scheduler.py --once` every 5 minutes, all day | `scripts/install_scheduled_task.ps1` | Persistent `data/live/scheduler_state.json`; Robinhood read client with `allow_writes=False` |
| 5 | Jobs inside it: `catalyst_watch` (600 s), `apex_scan` (1800 s), `volatility_daily` (after close +210 min), plus `price_refresh`, `flow_daily`, `data_freshness` and others | `scripts/run_scheduler.py` lines 662-1183 | Free-stack and EODHD keys; ntfy/SMTP for alerts; writes `data/live/`, `data/research/` |
| 6 | **Paper task** "JARVIS paper catalyst" (Alpaca paper, hypothesis H-e993e7f5df): every 10 min 09:30-16:00 ET weekdays | `docs/PAPER_TIMING_EXPERIMENT.md` step 5; per memory, approved but **not yet created** as of 2026-12-13 | Two Alpaca paper key pairs; `data/paper/` |
| 7 | Retired Webull tasks (`JARVIS paper trade`, `... AI`, `... snapshot`, `... review`) | `docs/SYSTEM_MAP.md` §7 item 1 | Nothing to move: retired |
| 8 | **`data/` tree**, not in git | `jarvis/paths.py` (`$JARVIS_DATA_ROOT`) | **27.4 GB** (measured 2026-12-13): `cache` 13.3 GB, `fundamentals` 7.3 GB, `panels` 4.1 GB, `research` 2.0 GB, `historical` 1.2 GB, everything else under 0.1 GB each |
| 9 | **Secrets in `.env`** | `jarvis/config.py` | Tiingo, FRED, Finnhub, Marketaux, SEC user agent, Webull (retired), Alpaca paper ×2, Alpaca data, Massive, FMP, Alpha Vantage, Twelve Data, Eulerpool, EODHD, ntfy topic, SMTP password, Robinhood account number |
| 10 | **Robinhood tokens** for the app's own read path | `jarvis/providers/broker/oauth.py`: OAuth 2.1 against `https://agent.robinhood.com/mcp/trading`, tokens in the **OS keyring** (Windows Credential Manager today), loopback redirect `http://127.0.0.1:8765/callback` | A keyring backend; a browser on the same machine for the redirect |
| 11 | **Claude Code credentials** | `%USERPROFILE%\.claude\.credentials.json` (Claude Code docs, read 2026-12-13) | The operator's claude.ai login, which also carries email, calendar and drive connectors |
| 12 | Tailscale | `paper_live.py` `tailscale_identity()` calls the local `tailscale` CLI; `_host_ok()` accepts the tailnet host only with `Tailscale-User-Login` equal to the owner | Tailscale installed and signed in on the same machine as the server |

Memory on this PC, measured 2026-12-13: 7.9 GB total. Claude Code CLI
processes running at the time used 75-188 MB working set each; the Python
processes (including MCP servers) up to 141 MB each. One agent turn is a
`claude` process plus its stdio MCP server, so roughly 0.3-0.4 GB; three at once
roughly 1-1.2 GB. That is an estimate from a snapshot, not a load test. The peak
of the overnight bar refresh and backtests (pandas over a 27 GB store) was not
measured: UNKNOWN.

## 2. How each item would move, and what is unknown

| Item | On a Linux server | Status |
|---|---|---|
| Web server and features | Pure Python, binds `127.0.0.1`; runs on Linux unchanged in principle. Windows-only details exist (`CREATE_NO_WINDOW`, the `tailscale.exe` fallback path, `jarvis.cmd`, `.pyw` launcher, `web_restart.py`'s detached restart). | Needs a port pass and a test run. Effort: small to medium. |
| Security checks | Unchanged. `tailscale serve` on Linux adds `Tailscale-User-Login` to proxied requests and is tailnet-only (Tailscale KB 1312, "last validated Jan 20, 2026", read 2026-12-13). The token, Host and Origin checks stay exactly as they are. | Works as designed if the server sits behind `tailscale serve`. |
| Claude Code sign-in | Two routes. **(a) `claude setup-token`**: a one-year token used via `CLAUDE_CODE_OAUTH_TOKEN`, runs on the subscription, but per the docs it "can't ... fetch claude.ai connectors" (code.claude.com/docs/en/authentication, read 2026-12-13). **(b) Full `/login` on the server**: the docs say that if no browser opens you copy the URL and paste the returned code into the terminal; credentials then live in `~/.claude/.credentials.json`, mode 0600. Community reports say the login can fail to persist or refresh on headless VMs (GitHub anthropics/claude-code issues 8938, 22992, 46259; read 2026-12-13). | Route (a) is documented and works for local MCP servers. Route (b) is documented but **UNVERIFIED on a headless box**; test before relying on it. |
| Robinhood connector in the chat | Today it comes from the claude.ai account (`mcp__claude_ai_robinhood-trading__*`). With route (a) it **disappears**. Replacement: add it as a project MCP server (`claude mcp add robinhood-trading --transport http https://agent.robinhood.com/mcp/trading`, per Robinhood's "Onboarding an external agent", read 2026-12-13) and authorise with `claude mcp login ... --no-browser` over `ssh -t` (Claude Code MCP docs; this part was read only as a summary, so UNVERIFIED). The `--disallowedTools` names would change with the server name and must be updated in the same commit, or the order tools would no longer be blocked. | **Blocking risk.** The order-tool block is keyed to tool names. Any move must re-prove it with `tests/unit/test_chat_guardrails.py` plus a manual check that the new names are refused. |
| Robinhood reads by the app (`real_book.py`) | Tokens are in the OS keyring. Headless Linux usually has no Secret Service, so `keyring` fails unless a backend is configured (an encrypted file backend or a headless gnome-keyring). The OAuth redirect is `127.0.0.1:8765`, the same port as the web server, so the sign-in needs the web server stopped and an SSH tunnel (`ssh -L 8765:127.0.0.1:8765`) from a machine with a browser. | Feasible, UNVERIFIED. Robinhood's article states no restriction on where the agent runs, device, IP or region, and says "any localhost platform" is supported; it says nothing about servers (UNKNOWN). Token lifetime: UNKNOWN. |
| Scheduled jobs | Task Scheduler → systemd timers (5-min monitor, 10-min paper runner). `MultipleInstances IgnoreNew` → `flock` or a systemd unit that is not re-entered. | Straightforward. One writer per data root (SYSTEM_MAP §7 audit note) still applies: the PC's task must be **disabled** before the server's starts. |
| `data/` | 27.4 GB to copy once. The 13.3 GB `cache` can be rebuilt rather than copied, at the cost of provider quota (Tiingo free-tier limits are UNVERIFIED per `CLAUDE.md`). | See section 5. |
| `.env` | Copied by hand over SSH or Tailscale, mode 0600, owned by a service user. Never through git or the Drive mirror. | Straightforward; see section 6 for what it exposes. |
| Alpaca paper | REST over HTTPS with API keys; no known location restriction. The Webull sandbox broke on an IP allowlist (memory, 2026-12-13); whether Alpaca paper has one: UNKNOWN, believed not. | Low risk. |
| Claude.ai connectors (email, calendar, drive) | Not available with route (a). That is a **security gain**: `docs/CHAT_ACCESS.md` lists "no connectors in the chat" as isolation step 1. | — |

## 3. Options

Prices read 2026-12-13 from the providers' own pages. EUR prices are shown in
EUR; no conversion rate was looked up.

RAM sizing for every option: Claude Code's documented minimum is "4 GB+ RAM"
(code.claude.com/docs/en/setup, read 2026-12-13) for the CLI itself. Three
agents (~1-1.2 GB, estimated above) plus the web server, the 5-minute scheduler
and the occasional pandas-heavy job means **8 GB is the sensible floor and 4 GB
is too small**. Disk: 27.4 GB of data today, so 80 GB is tight with OS and
growth; 160 GB is comfortable.

### Option A: a small VPS

| Provider and plan | vCPU / RAM / disk | Price per month | Notes | Source (read 2026-12-13) |
|---|---|---|---|---|
| Hetzner CX33 (cost-optimised, EU only) | 4 / 8 GB / 80 GB | €8.99 excl. VAT, incl. IPv4 | Page marks the cost-optimised line "currently unavailable" | hetzner.com/cloud/cost-optimized |
| Hetzner CPX32 (EU, Helsinki / Nuremberg) | 4 / 8 GB / 160 GB | €30.49 HEL1, €35.99 NBG1, excl. VAT | Create button also showed "currently unavailable" | hetzner.com/cloud/regular-performance |
| Hetzner CPX31 (US, Ashburn / Hillsboro) | 4 / 8 GB / 160 GB | €62.99 excl. VAT | US locations only | same |
| DigitalOcean Basic droplet | 4 / 8 GiB / 160 GiB | $48.00 | IPv4 included; backups +20% weekly or +30% daily | digitalocean.com/pricing/droplets |
| AWS Lightsail Linux | 2 / 8 GB / 160 GB | $44 | Bundle with public IPv4; snapshots $0.05/GB-month | aws.amazon.com/lightsail/pricing |

Hetzner backups are shown as "starting at €1.0980 excl. VAT"; the percentage
is not on the page (UNKNOWN). Hetzner raised prices during 2026 according to
third-party write-ups (e.g. agentdeals.dev, cloudspend.xyz); the figures above
are the provider's own page on 2026-12-13, but the "unavailable" labels mean
availability of a given plan is UNVERIFIED until an order is attempted.

Setup steps (effort: about a day of operator time, plus a few days of shaking
out Windows-only assumptions):

1. Create the server (Ubuntu LTS), a non-root service user, SSH keys only, a
   firewall that allows **no inbound ports** except SSH, ideally only over
   Tailscale.
2. Install Tailscale, sign in as the operator, enable HTTPS, `tailscale serve`
   to `127.0.0.1:8765`.
3. Clone the repo, create the venv, run the test suite (`pytest` must pass).
4. Copy `.env` by hand (0600). Configure a keyring backend; sign in to Robinhood
   through an SSH tunnel.
5. Install Claude Code; sign in (route (a) or (b), section 2); re-add the
   Robinhood MCP server; update and re-test the blocked-tool list.
6. Copy `data/` (section 5); disable the PC's scheduled tasks; start the
   systemd units on the server.
7. Run the prompt-injection check in `docs/CHAT_ACCESS.md` against the new chat.

### Option B: an always-on box at home

A mini PC (for example an Intel N150 with 16 GB RAM and 500 GB SSD) running
Linux or Windows, on the home network, with Tailscale.

- Price: one-off hardware, no monthly fee beyond electricity. Reviews from
  December 2024 quoted the Beelink EQ14 16 GB / 500 GB at about $190-230 on
  Amazon (gsmarena.com review); **today's price is UNVERIFIED**. Electricity
  draw and cost: UNVERIFIED.
- Secrets stay in the home. Windows on the box keeps every Windows-only detail
  working, including the keyring and the Robinhood loopback sign-in.
- Effort: buy, install, copy the repo and `data/` over the LAN, repeat the
  Tailscale and Claude Code sign-ins with a local browser. About half a day.
- Weakness: still depends on home power and internet.

### Option C: stay on the PC, always on

- Price: $0 extra. Tailscale Personal is "$0 Free forever", up to 6 users,
  "Unlimited user devices", "only suitable for non-commercial use"
  (tailscale.com/pricing, read 2026-12-13).
- Steps: set Windows power plan so the PC never sleeps; start Tailscale at boot
  (it runs as a service); start the web app at logon (the operator chose the
  "JARVIS App" shortcut over the scheduled task on 2026-12-13, so this needs
  their decision); enable auto-logon or move the server to a task that runs
  whether or not the user is logged on; turn on Windows Update active hours so
  restarts happen at night.
- Effort: under an hour.
- Weakness: 7.9 GB RAM shared with everything else the operator does on the PC;
  power and internet outages; Windows restarts for updates.

## 4. Private access

The site shows the real-money accounts and runs an agent with
`bypassPermissions` that can edit code. It must never be reachable from the
public internet.

| | Tailscale on the server (`tailscale serve`) | A proper login (reverse proxy + passwords/passkeys/OIDC on a public URL) |
|---|---|---|
| Who can reach the port | Only devices on the operator's tailnet; nothing is exposed publicly | Everyone on the internet reaches the login page |
| Identity | `Tailscale-User-Login`, already checked by `_host_ok()` against the owner | New code or a new proxy; a new place to get wrong |
| Attack surface | WireGuard, no open web port | TLS, login form, session cookies, password reset, rate limiting, bot traffic |
| Works with today's code | Yes, unchanged | No: `_host_ok()` would refuse the new host, and the only way to accept it would be to widen the Host check, which is ruled out |
| Cost | $0 on the Personal plan (above) | A domain, certificates, and upkeep |

**Recommendation: Tailscale, wherever the server runs.** It is what the code
already enforces, it keeps the port off the internet, and it needs no change to
the token, Origin or Host checks. Do not use Tailscale Funnel: Funnel is public
and its traffic "does not include identity headers" (Tailscale KB 1312), so the
owner check would correctly refuse every request, and anyone trying to "fix"
that would be weakening the check. Serve's identity headers are "not populated
for traffic originating from tagged devices", so the operator's phone and Mac
must stay ordinary user devices, not tagged ones.

## 5. Data and code sync: one home for `data/`

Rule already in the repo (SYSTEM_MAP §7, audit 2026-12-12): **one scheduler
writer per data root.** Two machines writing `data/live/scheduler_state.json`,
the catalyst log or the paper state would double-run jobs, double-spend
provider quotas and corrupt append-only records.

- **Single home:** whichever machine runs the scheduler owns `data/`. If the
  server moves, the server is the home, and the PC's "JARVIS monitor" and paper
  tasks are disabled the same hour.
- **One-time move:** stop the scheduler on the PC, copy `data/` (27.4 GB;
  `cache/` may be skipped and rebuilt), start it on the server. Never run both.
- **Going back:** the same move in reverse. Keep the PC copy read-only until the
  server has run cleanly for a week.
- **Code:** through GitHub only. The server pulls `main` (or a pinned release, as
  `scripts/release.py` does today for trading). The chat's commits on the server
  are pushed to a branch and reviewed, as on the PC. `.env` and `data/` never go
  through git.
- **The Mac and Google Drive:** the nightly mirror to `G:\My Drive\Jarvis`
  (memory, data-sources and drive notes) runs on the PC today. On a server it
  needs a different route (rclone or similar), and that route would put a Google
  credential on the server too: UNKNOWN effort, extra exposure.

## 6. Security: secrets on a third-party host

What would sit on the server's disk:

- every data-provider key in `.env`, the SMTP password and the ntfy topic;
- the Robinhood OAuth tokens, which give **read access to all Robinhood
  accounts** (account numbers, positions, balances, transactions) per Robinhood's
  onboarding article, and trading on the agentic account;
- the Claude credential: route (a) a one-year subscription token; route (b) a full
  claude.ai login, which also carries the email, calendar and drive connectors;
- the Alpaca paper keys (paper only, low value);
- the GitHub credential the chat uses to push.

What that exposes:

1. **The provider and its staff, and anyone who compromises the provider's
   control panel or the operator's account there**, can read the disk or take a
   snapshot. Disk encryption at rest by the provider does not protect against
   the provider.
2. **The agent itself.** `docs/CHAT_ACCESS.md`: the chat can read any file,
   including `.env` and broker tokens. On a server this is unchanged, but the
   host is now reachable by more parties.
3. A server is scanned continuously. A mistake in the firewall or an SSH
   password left on puts all of the above one step away.

Mitigations, in order of value:

1. **No public ports.** SSH and the web app only over Tailscale; the provider's
   firewall drops everything inbound.
2. **Run the chat as a separate user** without read access to `.env`,
   `conf/` and the token store (`docs/CHAT_ACCESS.md` option 3, "the only option
   on this list that makes credentials unreadable to it"). A fresh Linux server
   is the cheapest moment to do this.
3. **Route (a) for Claude** (`setup-token`): no claude.ai connectors, so a stolen
   token cannot send email; revocable; one-year expiry.
4. **Narrow keys**: only the keys the server's jobs use; Webull keys (retired)
   not copied at all.
5. **Rotate everything** if the server is ever retired or suspected compromised.
   List the rotation steps before moving, not after.
6. Provider account protected with a hardware key or TOTP; no shared login.

None of this changes the trading invariants: autonomy stays false, the capital
limit stays $0, `RiskManager` keeps its veto, the scheduler has no order path,
and no chat message becomes an order.

## 7. Comparison

| | A: VPS | B: home box | C: PC always on |
|---|---|---|---|
| Monthly cost | €8.99-€62.99 (Hetzner, excl. VAT) or $44-$48 (Lightsail, DigitalOcean), 8 GB plans, read 2026-12-13 | $0 monthly; hardware price UNVERIFIED; electricity UNVERIFIED | $0 |
| Needs the PC on | No | No | Yes |
| Needs home power and internet | No | Yes | Yes |
| Secrets leave the home | Yes | No | No |
| Robinhood chat connector | Must be rebuilt as a project MCP server; blocked-tool list rewritten and re-tested | Unchanged (if Windows) | Unchanged |
| Robinhood app reads | Keyring backend + SSH-tunnel sign-in, UNVERIFIED | Unchanged (if Windows) | Unchanged |
| Claude sign-in | `setup-token` documented; full login on headless UNVERIFIED | Normal browser login | Unchanged |
| Code changes | Linux port of Windows-only bits | None (Windows) | None |
| Effort | ~1 day + shake-out | ~half a day | < 1 hour |
| RAM for 3 agents | 8 GB plan chosen | 16 GB box | 7.9 GB shared with desktop use |

## 8. Recommendation

1. **Now: option C, stay on the PC.** Set it never to sleep, keep Tailscale
   running as a service, and decide how the web app starts after a reboot
   (shortcut at logon with auto-logon, or a task that runs whether the user is
   logged on). Cost $0, under an hour, nothing about security or the broker
   paths changes.
2. **If the PC being off or busy is the actual pain: option B**, an always-on
   mini PC at home, on Windows, with Tailscale. It solves "the PC must be on"
   without sending broker tokens to a third party and without rebuilding the
   Robinhood paths. Check today's hardware price first.
3. **Option A only if** the home internet or power is the problem, and only
   after: the chat runs as a separate user without access to secrets; Claude is
   signed in with `setup-token`; the Robinhood MCP server is re-added and the
   blocked-tool test passes under the new tool names; the Robinhood keyring and
   tunnelled sign-in have been tried on a throwaway server with no secrets of
   value. If chosen, a Hetzner CX33 or CPX32 (EU) is the cheapest 8 GB option on
   the pages read today; Lightsail at $44 is the cheapest US-located 8 GB option
   read.

In every case: Tailscale, never a public URL; the token, Host and Origin
checks stay as they are; one machine owns `data/`.

## 9. Open questions for the operator

1. Is the problem "the PC is off when I am away" (C or B fixes it) or "the
   house loses power or internet" (only A fixes it)?
2. Should the chat keep the Robinhood connector at all? Dropping it (and other
   connectors) is isolation step 1 in `docs/CHAT_ACCESS.md` and makes any move
   easier; the app's own read-only Robinhood client is unaffected.
3. How should the web app start after a reboot on the PC?

## Sources (all read 2026-12-13)

- Claude Code authentication: https://code.claude.com/docs/en/authentication
- Claude Code setup and system requirements: https://code.claude.com/docs/en/setup
- Claude Code MCP: https://code.claude.com/docs/en/mcp (headless `mcp login` read only in summary)
- Community reports on headless login: https://github.com/anthropics/claude-code/issues/8938, https://github.com/anthropics/claude-code/issues/22992, https://github.com/anthropics/claude-code/issues/46259
- Robinhood, Onboarding an external agent: https://robinhood.com/us/en/support/articles/onboarding-an-external-agent/
- Tailscale pricing: https://tailscale.com/pricing
- Tailscale Serve: https://tailscale.com/kb/1312/serve
- Hetzner: https://www.hetzner.com/cloud/cost-optimized, https://www.hetzner.com/cloud/regular-performance
- DigitalOcean: https://www.digitalocean.com/pricing/droplets
- AWS Lightsail: https://aws.amazon.com/lightsail/pricing/
- Mini PC (2024 review price, not current): https://www.gsmarena.com/beelink_eq14_minipc_with_intel_n150_review-news-65629.php
- Repo: `scripts/paper_live.py`, `scripts/web_features.py`, `jarvis/providers/broker/oauth.py`, `jarvis/apex/real_book.py`, `jarvis/config.py`, `scripts/install_scheduled_task.ps1`, `scripts/run_scheduler.py`, `docs/CHAT_ACCESS.md`, `docs/SYSTEM_MAP.md`, `docs/WEB_APP.md`, `.mcp.json`
- Measured on this PC 2026-12-13: `data/` size by folder; total RAM; working set of running `claude` and `python` processes
