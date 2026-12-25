"""Getting a scan result to a phone, without a model and without a paid provider.

The scheduler is a plain Python process. It cannot invoke a language model, so
"tell me while I am in class" needs a channel the process owns outright.

**Two channels, chosen for different failure modes.** ntfy is a push
notification -- it buzzes a phone, it is free, it needs no account, and it is one
HTTP POST. Email is the durable copy: it survives, it is searchable, and it
holds the full digest rather than a notification-sized summary. Configuring both
is the intended setup, and neither is required.

**Unconfigured is silent, never an error.** Every function here returns a status
rather than raising, and a missing credential produces "not configured" rather
than a traceback. This runs unattended inside a scheduled task, and a
notification failure must never be able to take down the scan that produced the
content -- the alert is the least important thing in the process.

**Configuration comes from `jarvis.config.Settings`, not from `os.environ`, and
that distinction was a live bug.** `.env` is loaded by pydantic into the
Settings object; it is NOT exported into the process environment. An earlier
version of this module read `os.environ` directly, so the scheduler saw no
channels at all and the scan would have run every thirty minutes reporting "no
channels configured" while `.env` was fully populated -- silent indefinitely,
and indistinguishable from a deliberate quiet mode.

**An empty string is not a credential.** Pydantic turns an unset-but-present
`APEX_SMTP_PASSWORD=` into `SecretStr("")`, which is not None and would make
email look configured right up until authentication failed. Every value here is
tested for content rather than for presence.

**Nothing is configured in source.** Safety invariant 11: secrets never appear
in source, logs, exceptions or git. `configured_channels()` reports which
channels are live WITHOUT echoing any value it read, so it is safe to log on
every run. The ntfy topic is registered in `SECRET_FIELDS` because the topic
name IS the credential -- anyone holding it can both read the alerts and publish
to the channel.

**Carrier email-to-SMS gateways are deliberately not special-cased.** An address
like `5551234567@vtext.com` works through the ordinary email path if the
operator wants it, but carriers filter and silently drop these and have been
withdrawing the gateways, so a delivery that looks successful here can simply
never arrive. ntfy is the honest recommendation and the reason there is no
`send_sms`.
"""

from __future__ import annotations

import smtplib
import urllib.error
import urllib.request
from dataclasses import dataclass
from email.message import EmailMessage

from pydantic import SecretStr

from jarvis.config import get_settings

__all__ = [
    "NotifyResult",
    "configured_channels",
    "send_all",
    "send_email",
    "send_ntfy",
]

NTFY_TOPIC_VAR = "APEX_NTFY_TOPIC"
EMAIL_TO_VAR = "APEX_EMAIL_TO"
SMTP_PASSWORD_VAR = "APEX_SMTP_PASSWORD"


def _text(value: str | SecretStr | None) -> str | None:
    """The value if it has content, else None.

    An empty string reaching this function means the variable exists in `.env`
    with nothing after the `=`, which is how a half-finished setup looks. It is
    an absence, not a credential.
    """
    if value is None:
        return None
    raw = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
    raw = raw.strip()
    return raw or None


@dataclass(frozen=True)
class NotifyResult:
    channel: str
    sent: bool
    detail: str

    def render(self) -> str:
        mark = "sent" if self.sent else "skipped"
        return f"{self.channel}: {mark} ({self.detail})"


def configured_channels() -> list[str]:
    """Which channels have credentials, naming no value that was read."""
    settings = get_settings()
    channels = []
    if _text(settings.apex_ntfy_topic):
        channels.append("ntfy")
    if _text(settings.apex_email_to) and _text(settings.apex_smtp_password):
        channels.append("email")
    return channels


def send_ntfy(title: str, body: str, *, priority: str = "default") -> NotifyResult:
    """Push to an ntfy topic. Free, no account, one POST.

    The topic name IS the credential -- anyone who knows it can publish to it and
    subscribe to it -- so it belongs in `.env` beside real secrets and should be
    long and unguessable rather than `apex-alerts`.
    """
    settings = get_settings()
    topic = _text(settings.apex_ntfy_topic)
    if not topic:
        return NotifyResult("ntfy", False, f"{NTFY_TOPIC_VAR} not set")

    server = (_text(settings.apex_ntfy_server) or "https://ntfy.sh").rstrip("/")
    request = urllib.request.Request(
        f"{server}/{topic}",
        data=body.encode("utf-8"),
        headers={
            "Title": title,
            "Priority": priority,
            "Tags": "chart_with_upwards_trend",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return NotifyResult("ntfy", True, f"HTTP {response.status}")
    except (urllib.error.URLError, OSError, TimeoutError) as exc:
        # Deliberately caught rather than raised: an unreachable notification
        # host must not take down the scan that produced the content.
        return NotifyResult("ntfy", False, f"{type(exc).__name__}")


def send_email(subject: str, body: str) -> NotifyResult:
    """Send the full digest over SMTP. Works to Outlook, Gmail, anything.

    Defaults target Gmail's submission port because an app password there is the
    least friction, but any host works: Outlook is smtp.office365.com. The
    recipient is unconstrained, so sending to an Outlook address from a Gmail
    sender is the ordinary case rather than a special one.
    """
    settings = get_settings()
    to_address = _text(settings.apex_email_to)
    password = _text(settings.apex_smtp_password)
    if not to_address or not password:
        return NotifyResult(
            "email", False, f"{EMAIL_TO_VAR} or {SMTP_PASSWORD_VAR} not set"
        )

    from_address = _text(settings.apex_email_from) or to_address
    host = _text(settings.apex_smtp_host) or "smtp.gmail.com"
    port = int(settings.apex_smtp_port or 587)

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = from_address
    message["To"] = to_address
    message.set_content(body)

    try:
        with smtplib.SMTP(host, port, timeout=20) as smtp:
            smtp.starttls()
            smtp.login(from_address, password)
            smtp.send_message(message)
        return NotifyResult("email", True, f"to {to_address.split('@')[-1]}")
    except (smtplib.SMTPException, OSError, TimeoutError) as exc:
        # The exception text can carry the address or the credential, so only
        # the type is reported. Invariant 11.
        return NotifyResult("email", False, f"{type(exc).__name__}")


#: ntfy.sh accepts a 4096-byte body. Staying well under it leaves room for the
#: summary line and a trim marker without ever risking a rejected POST.
NTFY_BODY_LIMIT = 3500


def send_all(title: str, body: str, *, summary: str | None = None) -> list[NotifyResult]:
    """Push the summary AND the content that makes it actionable, then email it.

    The summary leads so the notification preview stays scannable -- that half
    of the original design was right, and four hundred words in a preview is
    dismissed unread. What was wrong was sending ONLY the summary.

    "2 new, 0 broken; top NMM at 0.83" does not name the two new candidates,
    give the reason a thesis broke, or show a held position's drift. It cannot
    be acted on without going to a computer, which defeats the point of a push
    to someone who asked to be told while they are in class. The full body was
    reachable only by email, and email has been inert since it was built for
    want of an app password -- so in practice the operator has been receiving a
    count and a single ticker.

    The measured digest is about 1.1KB against ntfy's 4KB body limit, so the
    split was never a platform constraint. It is trimmed rather than assumed to
    fit, because the digest grows with the number of names it has to report.
    """
    lead = summary or ""
    detail = (lead + "\n\n" + body) if lead else body
    if len(detail.encode("utf-8")) > NTFY_BODY_LIMIT:
        # Trim on the ENCODED length, not the character count: a multi-byte
        # character counted as one would let the POST exceed the limit.
        clipped = detail.encode("utf-8")[:NTFY_BODY_LIMIT].decode(
            "utf-8", errors="ignore"
        )
        detail = clipped + "\n[trimmed -- full digest by email]"
    return [
        send_ntfy(title, detail),
        send_email(title, body),
    ]


def outbox_sink(title: str, body: str) -> NotifyResult:
    """Adapt `send_all` to `jarvis.alerting.outbox` delivery semantics.

    Any channel delivered -> sent. Every failure happened before a request
    left this machine (a channel not configured, or a URLError, which urllib
    raises for DNS, refused and connect-timeout failures) -> a definite failure
    the outbox may retry. Anything else (a read timeout after the POST, an
    SMTP error mid-session) may have been delivered, so it raises and the
    outbox records UNKNOWN instead of resending.
    """
    lead, _, rest = body.partition("\n\n")
    results = send_all(title, rest or lead, summary=lead if rest else None)
    detail = "; ".join(r.render() for r in results)
    if any(r.sent for r in results):
        return NotifyResult("outbox", True, detail)
    definite = {"URLError", "ConnectionRefusedError", "gaierror"}
    if all(r.detail.endswith("not set") or r.detail in definite for r in results):
        return NotifyResult("outbox", False, detail)
    raise RuntimeError("delivery outcome unknown")
