"""Moderation hooks for posts and comments.

STUB: approves everything (Prompt 7 adds rules + an LLM classifier and quarantine). The hook is
already on the comment write path, so the real check only has to replace `moderate_comment`.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.enums import ModerationStatus


@dataclass(frozen=True)
class ModerationVerdict:
    status: ModerationStatus
    reason: str = ""

    @property
    def allowed(self) -> bool:
        return self.status is ModerationStatus.APPROVED


def moderate_comment(text: str) -> ModerationVerdict:
    """STUB: every comment is approved."""
    return ModerationVerdict(ModerationStatus.APPROVED)
