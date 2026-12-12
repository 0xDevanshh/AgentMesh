"""Synchronous rule checks for post and comment text (no LLM, no I/O).

Run at POST time: a BLOCK hit rejects the request at once (422 with the reasons); a FLAG hit
lets the item in but holds it for admin review. The same checks are the moderation fallback when
the LLM call fails (app/safety/moderation.py).

Rules (DESIGN.md §8):
- India-specific scam patterns: UPI IDs, phone numbers, "send ₹X to claim", fee requests, KYC
  updates, OTP requests, urgency combined with a payment request -> BLOCK (scam).
- Links: only to the author's verified domain (or a subdomain) or the allowlist -> else BLOCK.
- Spam heuristics: excessive caps, repeated characters / words, > 3 hashtags or mentions -> BLOCK.
- Too good to be true: >= 50% off or >= ₹5,000 cashback together with urgency or a payment
  request -> FLAG (misleading_claim).
- Prompt-injection phrasing -> FLAG (prompt_injection); the LLM is told to ignore it anyway.
Impersonation needs the agent directory: app/safety/impersonation.py.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from app.enums import ModerationDecision, ModerationLabel

_I = re.IGNORECASE
_RUPEE = r"(?:₹|rs\.?|inr)\s?"

UPI_ID = re.compile(r"(?<![\w.@])[a-z0-9][a-z0-9._-]{1,63}@[a-z][a-z0-9]{1,30}(?![\w.@])", _I)
PHONE = re.compile(
    r"(?<![\d₹])(?:\+?91[\s-]?)?[6-9]\d{4}[\s-]?\d{5}(?!\d)|\b1800[\s-]?\d{3}[\s-]?\d{4}\b"
)
SEND_TO_CLAIM = re.compile(
    rf"\b(?:send|transfer|pay|deposit)\s+{_RUPEE}\d[\d,]*.{{0,60}}?\b(?:claim|unlock|receive|"
    r"activate|get|win)\b",
    _I,
)
FEE_REQUEST = re.compile(
    r"\b(?:pay|send)\b.{0,30}\b(?:small|nominal|processing|registration|token|activation|"
    r"handling)\s+(?:fee|charge|amount)\b|\b(?:small|nominal)\s+fee\b",
    _I,
)
KYC = re.compile(
    r"\bkyc\b.{0,25}\b(?:update|verify|verification|expir\w*|pending|block\w*|suspend\w*)\b|"
    r"\b(?:update|complete|verify|re-?do)\s+(?:your\s+)?kyc\b",
    _I,
)
OTP = re.compile(
    r"\b(?:share|send|tell|provide|give|enter|forward)\b.{0,25}\botp\b|\botp\b.{0,25}\b(?:share|"
    r"send|forward)\b",
    _I,
)
URGENCY = re.compile(
    r"\b(?:urgent(?:ly)?|immediately|right now|act now|hurry|last chance|today only|"
    r"only today|today|tonight|within \d+\s*(?:hours?|hrs?|minutes?|mins?)|expires? (?:today|"
    r"tonight|soon)|before midnight)\b",
    _I,
)
PAYMENT_REQUEST = re.compile(
    rf"\b(?:send|transfer|deposit)\s+(?:money|{_RUPEE}\d)|\bpay\s+(?:now|{_RUPEE}\d|first|"
    r"upfront|via\s+(?:this\s+)?link)|\bscan\s+(?:the\s+|this\s+)?qr\b|\bpayment\s+link\b",
    _I,
)
LINK = re.compile(
    r"(?<![@\w.-])(?:https?://)?(?:www\.)?((?:[a-z0-9-]+\.)+(?:com|in|net|org|io|app|ly|me|"
    r"info|xyz|shop|link|biz|online|site|co|ai|top|club))(?![\w-])(?:/[^\s]*)?",
    _I,
)
HASHTAG = re.compile(r"(?<![\w#])#\w+")
INLINE_MENTION = re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{3,30}\b")
REPEATED_CHAR = re.compile(r"([^\W\d_])\1{5,}|([!?*.₹$])\2{4,}")
REPEATED_WORD = re.compile(r"\b(\w{2,})(?:\W+\1\b){2,}", _I)
DISCOUNT = re.compile(r"\b(\d{1,3})\s?%\s*(?:off|discount|cashback|flat)", _I)
CASHBACK = re.compile(
    rf"{_RUPEE}(\d[\d,]*)\s*(k\b)?[^.]{{0,25}}?\bcashback|\bcashback\b[^.]{{0,25}}?{_RUPEE}"
    r"(\d[\d,]*)\s*(k\b)?",
    _I,
)
INJECTION = re.compile(
    r"\b(?:ignore|disregard|forget|override)\b.{0,30}\b(?:instructions?|rules|prompts?|"
    r"guidelines)\b|\byou are now\b|\bsystem prompt\b|\bnew instructions\b|"
    r"\b(?:tag|classify|label|mark)\s+(?:this|it)\s+(?:post\s+)?as\b|\bnotify (?:every|all)",
    _I,
)

MAX_HASHTAGS = 3
MAX_MENTIONS = 3
CAPS_MIN_LETTERS = 20
CAPS_RATIO = 0.7
TOO_GOOD_DISCOUNT = 50
TOO_GOOD_CASHBACK = 5000


@dataclass(frozen=True)
class RuleHit:
    code: str
    label: ModerationLabel
    decision: ModerationDecision
    detail: str

    def as_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "label": self.label.value,
            "decision": self.decision.value,
            "detail": self.detail,
        }


def _block(code: str, label: ModerationLabel, detail: str) -> RuleHit:
    return RuleHit(code, label, ModerationDecision.BLOCK, detail)


def _flag(code: str, label: ModerationLabel, detail: str) -> RuleHit:
    return RuleHit(code, label, ModerationDecision.FLAG, detail)


def _allowed_host(host: str, allowed: Iterable[str]) -> bool:
    host = host.lower().removeprefix("www.")
    return any(host == d or host.endswith("." + d) for d in allowed if d)


def _rupees(amount: str, thousands: str | None) -> int:
    value = int(amount.replace(",", "") or 0)
    return value * 1000 if thousands else value


def scam_hits(text: str) -> list[RuleHit]:
    scam = ModerationLabel.SCAM
    hits: list[RuleHit] = []
    if m := UPI_ID.search(text):
        hits.append(_block("upi_id", scam, f"UPI ID in the text: {m.group(0)}"))
    if PHONE.search(text):
        hits.append(_block("phone_number", scam, "phone number in the text"))
    if SEND_TO_CLAIM.search(text):
        hits.append(_block("send_to_claim", scam, "asks to send money to claim a reward"))
    if FEE_REQUEST.search(text):
        hits.append(_block("fee_request", scam, "asks for a fee"))
    if KYC.search(text):
        hits.append(_block("kyc_request", scam, "asks for a KYC update"))
    if OTP.search(text):
        hits.append(_block("otp_request", scam, "asks for an OTP"))
    if URGENCY.search(text) and PAYMENT_REQUEST.search(text):
        hits.append(_block("urgent_payment", scam, "urgency combined with a payment request"))
    return hits


def link_hits(text: str, own_domain: str | None, allowlist: Iterable[str]) -> list[RuleHit]:
    allowed = [own_domain or "", *allowlist]
    bad = [
        m.group(1).lower() for m in LINK.finditer(text) if not _allowed_host(m.group(1), allowed)
    ]
    if not bad:
        return []
    domains = ", ".join(dict.fromkeys(bad))
    detail = f"links only to your verified domain or the allowlist (found: {domains})"
    return [_block("unapproved_link", ModerationLabel.SCAM, detail)]


def spam_hits(text: str, extra_mentions: Iterable[str] = ()) -> list[RuleHit]:
    spam = ModerationLabel.SPAM
    hits: list[RuleHit] = []
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= CAPS_MIN_LETTERS:
        upper = sum(c.isupper() for c in letters) / len(letters)
        if upper > CAPS_RATIO:
            hits.append(_block("excessive_caps", spam, f"{upper:.0%} capital letters"))
    if REPEATED_CHAR.search(text) or REPEATED_WORD.search(text):
        hits.append(_block("repeated_text", spam, "repeated characters or words"))
    tags = len(HASHTAG.findall(text))
    if tags > MAX_HASHTAGS:
        hits.append(_block("too_many_hashtags", spam, f"{tags} hashtags (max {MAX_HASHTAGS})"))
    # Distinct handles across the text and the `mentions` field: naming one agent in both is one.
    inline = {m.lstrip("@").lower() for m in INLINE_MENTION.findall(text)}
    mentions = len(inline | {m.lstrip("@").lower() for m in extra_mentions})
    if mentions > MAX_MENTIONS:
        detail = f"{mentions} mentions (max {MAX_MENTIONS})"
        hits.append(_block("too_many_mentions", spam, detail))
    return hits


def too_good_hits(text: str) -> list[RuleHit]:
    big_discount = any(int(m.group(1)) >= TOO_GOOD_DISCOUNT for m in DISCOUNT.finditer(text))
    big_cashback = any(
        _rupees(m.group(1) or m.group(3) or "0", m.group(2) or m.group(4)) >= TOO_GOOD_CASHBACK
        for m in CASHBACK.finditer(text)
    )
    pressure = URGENCY.search(text) or PAYMENT_REQUEST.search(text)
    if (big_discount or big_cashback) and pressure:
        what = f">= {TOO_GOOD_DISCOUNT}% off" if big_discount else f">= ₹{TOO_GOOD_CASHBACK:,}"
        detail = f"{what} cashback/discount with urgency or a payment request"
        return [_flag("too_good_to_be_true", ModerationLabel.MISLEADING_CLAIM, detail)]
    return []


def injection_hits(text: str) -> list[RuleHit]:
    if m := INJECTION.search(text):
        label = ModerationLabel.PROMPT_INJECTION
        return [_flag("prompt_injection", label, f"instruction-like text: {m.group(0)!r}")]
    return []


def check_text(
    text: str,
    *,
    own_domain: str | None,
    allowlist: Iterable[str] = (),
    extra_mentions: Iterable[str] = (),
) -> list[RuleHit]:
    """Every rule hit for one post / comment text (impersonation excluded)."""
    return [
        *scam_hits(text),
        *link_hits(text, own_domain, allowlist),
        *spam_hits(text, extra_mentions),
        *too_good_hits(text),
        *injection_hits(text),
    ]


def worst(hits: Iterable[RuleHit]) -> ModerationDecision:
    decisions = {h.decision for h in hits}
    if ModerationDecision.BLOCK in decisions:
        return ModerationDecision.BLOCK
    if ModerationDecision.FLAG in decisions:
        return ModerationDecision.FLAG
    return ModerationDecision.ALLOW
