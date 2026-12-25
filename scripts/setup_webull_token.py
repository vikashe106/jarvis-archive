"""One-time interactive setup for the Webull OpenAPI access token.

Webull's market-data endpoints need three things, and holding only the first two
is what a 401 `x-access-token is missing or invalid` means:

    1. an App Key and App Secret          -> .env, already done
    2. an OpenAPI market-data subscription -> bought on Webull's site
    3. a VERIFIED access token             -> this script

The token is the part that cannot be automated. Creating one puts it in
`PENDING` and sends an SMS code to the phone on the Webull account; it becomes
`NORMAL` only after the code is entered in the Webull MOBILE APP, under
Menu -> Messages -> OpenAPI Notifications. If that does not happen within five
minutes the token expires and the whole dance starts over.

**Run this once, at a keyboard, with your phone.** After that the SDK stores the
token and reuses it, so the scheduler runs unattended. Two things end that:

  - 15 consecutive days without a call marks the token INVALID
  - the token can be revoked from the Webull account at any time

Both look identical from the scheduler's side -- prices simply stop arriving --
which is the reason the staleness guard exists and is not optional here.

Usage:

    .\\.venv\\Scripts\\python.exe scripts\\setup_webull_token.py
    .\\.venv\\Scripts\\python.exe scripts\\setup_webull_token.py --check
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from jarvis.config import Settings  # noqa: E402


def _rule(text: str) -> None:
    print(f"\n{text}\n{'=' * len(text)}")


def build_client(settings: Settings):
    from webull.core.client import ApiClient

    if not settings.configured_providers()["webull"]:
        raise SystemExit(
            "WEBULL_APP_KEY / WEBULL_APP_SECRET are not set in .env.\n"
            "These come from developer.webull.com -> App Key / App Secret, and are\n"
            "NOT the same as a market-data subscription bought inside the Webull app."
        )
    return ApiClient(
        settings.webull_app_key.get_secret_value(),
        settings.webull_app_secret.get_secret_value(),
        settings.webull_region,
    )


def check(settings: Settings) -> int:
    """Try one real market-data call and report precisely what is missing."""
    from jarvis.providers.market.webull import (
        WebullError,
        WebullIpNotAllowed,
        WebullMarketData,
        WebullNotEntitled,
    )

    _rule("Webull market data check")
    try:
        feed = WebullMarketData()
        ok, message = feed.probe("AAPL")
    except Exception as exc:
        # One classifier, shared with the provider, so the three refusals that
        # all arrive as one SDK exception type keep their different fixes.
        classified = (
            exc
            if isinstance(exc, WebullError)
            else (WebullMarketData.classify(exc) or exc)
        )
        if isinstance(classified, WebullIpNotAllowed):
            print(f"  IP NOT ALLOWED  {classified}")
            return 4
        if isinstance(classified, WebullNotEntitled):
            print(f"  NOT ENTITLED  {classified}")
            return 2
        text = str(classified)
        if "access token" in text:
            print("  NO TOKEN      the credentials sign correctly, but there is no")
            print("                verified access token yet. Run this script with no")
            print("                arguments to create and verify one.")
            return 3
        print(f"  FAILED        {type(classified).__name__}: {text[:300]}")
        return 1

    if ok:
        print(f"  OK            {message}")
        return 0
    print(f"  FAILED        {message}")
    return 1


def setup(settings: Settings) -> int:
    from webull.core.http.initializer.client_initializer import ClientInitializer

    _rule("Webull access token setup")
    print("This creates a token and waits up to five minutes for you to verify it.")
    print("Have your phone ready BEFORE continuing.\n")
    print("  1. Webull will text a code to the phone on your Webull account")
    print("  2. Open the Webull MOBILE APP")
    print("  3. Go to:  Menu  ->  Messages  ->  OpenAPI Notifications")
    print("  4. Enter the code there\n")
    print("If five minutes pass without verification the token expires and you")
    print("will need to run this again.\n")

    try:
        input("Press Enter when you are ready to start the five-minute window... ")
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled. Nothing was created.")
        return 1

    client = build_client(settings)
    print("\nCreating token and waiting for verification...")
    try:
        ClientInitializer.init_token(client)
    except Exception as exc:
        text = str(exc)
        print(f"\n  FAILED: {type(exc).__name__}: {text[:400]}")
        if "ERROR_INIT_TOKEN" in text or "not verified" in text:
            print(
                "\n  The token was created but never verified. That is the five-minute\n"
                "  window closing, not a credential problem. Re-run and complete the\n"
                "  app step more quickly."
            )
        return 1

    print("  Token verified and stored.\n")
    return check(settings)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="only test whether market data works; create nothing",
    )
    args = parser.parse_args()

    settings = Settings()
    if args.check:
        return check(settings)

    code = check(settings)
    if code == 0:
        print("\nA verified token is already in place. Nothing to do.")
        return 0
    if code == 2:
        print(
            "\nThe token is not the problem -- the OpenAPI market-data subscription\n"
            "is. An in-app Level 1/Level 2 subscription does not carry over to the\n"
            "API; it has to be bought for OpenAPI specifically."
        )
        return 2
    return setup(settings)


if __name__ == "__main__":
    raise SystemExit(main())
