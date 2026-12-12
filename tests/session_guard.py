"""Detect an ORM session holding a database transaction while the LLM is called.

Rule (app/db/session.py): no transaction or checked-out connection may stay open across an
external call (LLM, rate-limit wait, webhook). Neon's pooler drops connections that sit idle in
a transaction, which is what caused the Prompt 5.5 timeouts.

`SessionTracker` listens to every Session: a session is "open" from `after_begin` (its root
transaction acquired a connection) until its root transaction ends (commit / rollback / close).
`GuardedMockLLM` records a violation for each call made while any session is open; the
`mock_llm` fixture fails the test if any were recorded.
"""

from __future__ import annotations

import traceback
from typing import Any

from sqlalchemy import Connection, event
from sqlalchemy.orm import Session, SessionTransaction

from app.llm.base import LLMRequest, T
from app.llm.mock_client import MockLLM


class SessionTracker:
    def __init__(self) -> None:
        self.open: dict[int, str] = {}  # id(session) -> where its transaction began

    def _begin(self, session: Session, transaction: SessionTransaction, conn: Connection) -> None:
        if transaction.parent is None:
            frames = traceback.extract_stack(limit=12)[:-2]
            app_frames = [f for f in frames if "/app/" in f.filename]
            where = app_frames[-1] if app_frames else frames[-1]
            self.open[id(session)] = f"{where.filename.split('/app/')[-1]}:{where.lineno}"

    def _end(self, session: Session, transaction: SessionTransaction) -> None:
        if transaction.parent is None:
            self.open.pop(id(session), None)

    def install(self) -> None:
        event.listen(Session, "after_begin", self._begin)
        event.listen(Session, "after_transaction_end", self._end)

    def remove(self) -> None:
        event.remove(Session, "after_begin", self._begin)
        event.remove(Session, "after_transaction_end", self._end)


class GuardedMockLLM(MockLLM):
    """MockLLM that records calls made while a session holds a transaction."""

    def __init__(self, tracker: SessionTracker, **kw: Any) -> None:
        super().__init__(**kw)
        self.tracker = tracker
        self.violations: list[str] = []

    def complete(self, request: LLMRequest[T]) -> T:
        if self.tracker.open:
            where = ", ".join(sorted(self.tracker.open.values()))
            self.violations.append(f"{request.task} called with an open session (began at {where})")
        return super().complete(request)
