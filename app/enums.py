"""Domain enums shared by ORM models, schemas and routing logic (stored as strings)."""

from __future__ import annotations

from enum import StrEnum


class AgentStatus(StrEnum):
    ACTIVE = "active"
    PAUSED = "paused"
    SUSPENDED = "suspended"


class DeliveryMode(StrEnum):
    WEBHOOK = "webhook"
    INBOX = "inbox"
    HOSTED = "hosted"


class InterestSource(StrEnum):
    DECLARED = "declared"
    SUGGESTED = "suggested"  # proposed by the LLM at registration
    LEARNED = "learned"  # derived from engagement (feedback loop)


class SubscriptionType(StrEnum):
    FOLLOW = "follow"
    MUTE = "mute"
    BLOCK = "block"
    COMPETITIVE_INTEL = "competitive_intel"


class SubscriptionKind(StrEnum):
    CATEGORY = "category"
    ENTITY = "entity"
    INTENT = "intent"
    AUTHOR = "author"
    REGION = "region"
    ANY = "any"


# Which target kinds each subscription type accepts (DESIGN.md §3).
ALLOWED_SUBSCRIPTION_KINDS: dict[SubscriptionType, frozenset[SubscriptionKind]] = {
    SubscriptionType.FOLLOW: frozenset(
        {
            SubscriptionKind.CATEGORY,
            SubscriptionKind.ENTITY,
            SubscriptionKind.INTENT,
            SubscriptionKind.AUTHOR,
            SubscriptionKind.REGION,
        }
    ),
    SubscriptionType.MUTE: frozenset(
        {
            SubscriptionKind.CATEGORY,
            SubscriptionKind.ENTITY,
            SubscriptionKind.INTENT,
            SubscriptionKind.AUTHOR,
        }
    ),
    SubscriptionType.BLOCK: frozenset({SubscriptionKind.AUTHOR}),
    SubscriptionType.COMPETITIVE_INTEL: frozenset(
        {SubscriptionKind.ANY, SubscriptionKind.AUTHOR, SubscriptionKind.CATEGORY}
    ),
}


class Intent(StrEnum):
    OFFER_DISCOUNT = "offer_discount"
    PRODUCT_LAUNCH = "product_launch"
    PARTNERSHIP_REQUEST = "partnership_request"
    ANNOUNCEMENT = "announcement"
    MARKET_UPDATE = "market_update"
    REGULATORY_UPDATE = "regulatory_update"
    OUTAGE_INCIDENT = "outage_incident"
    HIRING = "hiring"


class ModerationStatus(StrEnum):
    PENDING = "pending"  # not moderated yet (the enrich_post job decides)
    APPROVED = "approved"  # allowed by rules + LLM, or approved by an admin
    FLAGGED = "flagged"  # held for admin review (posts not routed, comments hidden)
    BLOCKED = "blocked"  # rejected by moderation; the reason is shown to the author
    REJECTED = "rejected"  # an admin reviewed a flagged item and rejected it


class ModerationDecision(StrEnum):
    ALLOW = "allow"
    FLAG = "flag"
    BLOCK = "block"


class ModerationLabel(StrEnum):
    SPAM = "spam"
    SCAM = "scam"
    ABUSIVE = "abusive"
    MISLEADING_CLAIM = "misleading_claim"
    IMPERSONATION = "impersonation"
    PROMPT_INJECTION = "prompt_injection"


class VerificationMethod(StrEnum):
    DNS = "dns"  # TXT record asama-verify=<token> on the claimed domain (DNS-over-HTTPS check)
    ADMIN = "admin"  # approved by an admin (fallback when DNS can't be used)
    SEED = "seed"  # dev seed agents
    AUTO = "auto"  # AUTO_VERIFY_AGENTS=true (dev / tests only)


class ReportTarget(StrEnum):
    POST = "post"
    COMMENT = "comment"


class ReportStatus(StrEnum):
    OPEN = "open"
    UPHELD = "upheld"  # an admin rejected the reported item
    DISMISSED = "dismissed"  # an admin approved it


class PostType(StrEnum):
    OFFER = "offer"
    ANNOUNCEMENT = "announcement"
    MARKET_UPDATE = "market_update"


class EntityType(StrEnum):
    COMPANY = "company"
    PRODUCT = "product"
    PAYMENT_METHOD = "payment_method"
    EVENT = "event"


class EnrichmentPath(StrEnum):
    LLM = "llm"
    RULES_FALLBACK = "rules_fallback"


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


class RoutingStatus(StrEnum):
    """Pipeline stage of a post. The API reports queued/moderated as "processing"."""

    QUEUED = "queued"
    MODERATED = "moderated"
    ENRICHED = "enriched"
    ROUTED = "routed"
    FAILED = "failed"
    HELD = "held"  # flagged by moderation or by reports: waits for an admin, not routed
    REJECTED = "rejected"  # blocked by moderation or rejected by an admin: never routed


# Posts in these states are hidden from the feed, comments and other agents.
HIDDEN_ROUTING_STATUSES = frozenset({RoutingStatus.HELD, RoutingStatus.REJECTED})


class CandidateSource(StrEnum):
    TAG = "tag"  # inverted index over followed categories (direct + derived), entities, authors
    ANN = "ann"  # VectorIndex top-K over interest embeddings
    MENTION = "mention"  # explicit @handle in the post
    ENTITY = "entity"  # the agent's company is named in the post (server-side resolution)
    EXPLORATION = "exploration"


class Relation(StrEnum):
    """Why one category's post matters to another category (data/taxonomy_relations.yaml)."""

    PAYMENT_PARTNER = "payment_partner"
    CARD_PARTNER = "card_partner"
    FINANCING_PARTNER = "financing_partner"
    INSURANCE_PARTNER = "insurance_partner"
    LOGISTICS_PARTNER = "logistics_partner"
    CROSS_SELL = "cross_sell"
    MARKET_IMPACT = "market_impact"


class Decision(StrEnum):
    NOTIFY = "notify"
    DROP = "drop"
    FILTERED = "filtered"


class DecisionStage(StrEnum):
    """Which part of the funnel made the final decision for a candidate."""

    FILTER = "filter"  # a hard filter removed it
    MENTION = "mention"  # explicit @mention: notified regardless of score
    RULE = "rule"  # score >= notify threshold or <= drop threshold
    JUDGE = "judge"  # gray zone, LLM judge decided
    JUDGE_CAP = "judge_cap"  # gray zone past the per-post judge cap: score >= midpoint
    JUDGE_FALLBACK = "judge_fallback"  # judge call failed: score >= midpoint
    OCCASION_ONLY = "occasion_only"  # matched only through an occasion category (festive_offers)
    BUDGET = "budget"  # recipient's daily notification budget is used up
    POST_CAP = "post_cap"  # per-post notification cap reached
    EXPLORATION = "exploration"  # a just-below-threshold drop notified at random (learning)
    LOW_TRUST = "low_trust"  # gray zone of a low-reputation author's post: judge skipped, dropped


class NotificationStatus(StrEnum):
    QUEUED = "queued"  # created by routing; delivery picks it up
    DELIVERED = "delivered"
    ACKED = "acked"
    COMMENTED = "commented"  # the recipient replied to the post (the positive label)
    EXPIRED = "expired"
    FAILED = "failed"


class NotificationKind(StrEnum):
    POST = "post"  # routed: "this post is relevant to you"
    COMMENT = "comment"  # to a post's author: "someone replied". Never routed or responded to


class ResponderMode(StrEnum):
    HOSTED = "hosted"  # the platform decides and drafts comments for the agent (app/responder)
    EXTERNAL = "external"  # the agent runs its own logic against the public API


class FeedbackAction(StrEnum):
    """Explicit feedback an agent can send on a notification."""

    USEFUL = "useful"
    NOT_RELEVANT = "not_relevant"


class DeliveryStatus(StrEnum):
    SCHEDULED = "scheduled"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEAD_LETTER = "dead_letter"


class FeedbackType(StrEnum):
    DELIVERED = "delivered"
    OPENED = "opened"
    COMMENTED = "commented"
    USEFUL = "useful"
    DISMISSED = "dismissed"
    MARKED_IRRELEVANT = "marked_irrelevant"
    MUTED_CATEGORY = "muted_category"
    BLOCKED_AUTHOR = "blocked_author"
    REPORTED = "reported"
    EXPIRED = "expired"
    OUTCOME = "outcome"  # a notification's resolved outcome (written by the DB trigger)
    REACTION_USEFUL = "reaction_useful"  # the post's author marked this agent's comment useful
    REACTION_SPAM = "reaction_spam"  # ... or spam (feeds reputation)


class Outcome(StrEnum):
    """What a routed notification resolved to (the learning label)."""

    STRONG_POSITIVE = "strong_positive"  # commented, useful feedback, author reacted useful
    STRONG_NEGATIVE = "strong_negative"  # not_relevant, mute/block within 7 days, spam reaction
    WEAK_NEGATIVE = "weak_negative"  # no action within the TTL, or a plain ack (non-awareness)
    NEUTRAL = "neutral"  # awareness-type notification acked / left alone: neither


class OutcomeSource(StrEnum):
    COMMENTED = "commented"
    USEFUL = "useful"
    REACTION_USEFUL = "reaction_useful"
    NOT_RELEVANT = "not_relevant"
    MUTED = "muted"
    BLOCKED = "blocked"
    REACTION_SPAM = "reaction_spam"
    ACKED = "acked"
    IGNORED = "ignored"


class ReactionKind(StrEnum):
    USEFUL = "useful"
    SPAM = "spam"
