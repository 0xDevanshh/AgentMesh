"""Shared fixtures. Tests run offline except for the test database: mock LLM, hashing embedder,
jobs drained synchronously (worker_mode=manual), Postgres + pgvector at TEST_DATABASE_URL.

Database isolation (every round trip to Neon costs ~100-150 ms, so setup is paid once):
- `pg_engine` (session scope): connects to TEST_DATABASE_URL (asserted != DATABASE_URL), runs
  Alembic migrations once, empties every table and seeds the 15 seed agents plus two neutral news
  authors ONCE, committed (`SESSION_SEED` keeps their API keys).
- `db_conn` (per test): one connection with an open transaction that is rolled back after the
  test. Tests that don't ask for `seeded` start from a clean slate: the tables are truncated
  *inside* that transaction, so the rollback restores the seed. Sessions bind to the connection:
  the transactional factory with join_transaction_mode="create_savepoint" (app commits become
  SAVEPOINT releases), the autocommit factory with "rollback_only" (no savepoint round trips).
- `committed_db`: for the few tests that need real commits seen by other connections (SKIP
  LOCKED with concurrent workers, the background asyncio worker). Starts empty; afterwards every
  table is emptied and the session seed is restored with the same keys.
Pure-logic tests request none of these, so they never open a connection; they are the
`make test-fast` set (`-m "not db"`). `@pytest.mark.slow` tests run only with RUN_SLOW=1
(`make test-all`).
"""

from __future__ import annotations

import os

# Never touch the network for models from tests (must be set before huggingface_hub is imported).
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collections.abc import Callable, Iterator
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import Connection, Engine, text
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.container import Container, build_container
from app.db.base import Base
from app.db.session import RetryingSession, create_db_engine, create_session_factory
from app.embeddings.hashing import HashingEmbedder
from app.llm.mock_client import MockLLM
from app.main import create_app
from app.schemas.agent import AgentRegister, InterestIn
from tests.helpers import (
    DatabaseNotConfiguredError,
    RegisterFn,
    get_test_database_url,
    make_settings,
)
from tests.session_guard import GuardedMockLLM, SessionTracker
from tests.webhook_fakes import FakeReceiver, FakeResolver

DB_FIXTURES = {"pg_engine", "db_conn", "session_factory", "committed_db", "container", "client"}
SESSION_SEED: dict[str, str] = {}  # handle -> API key of the session-wide seeded agents

NEWS_AUTHORS = (("fueldesk", "Fuel Price Desk", "fuel_energy"),
                ("marketsdesk", "Markets Desk", "investments"))  # fmt: skip


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    run_slow = bool(os.environ.get("RUN_SLOW"))
    skip_slow = pytest.mark.skip(reason="slow: set RUN_SLOW=1 or run `make test-all`")
    run_live = bool(os.environ.get("RUN_LIVE"))
    skip_live = pytest.mark.skip(reason="live: real Groq calls; set RUN_LIVE=1 (`make test-live`)")
    for item in items:
        if DB_FIXTURES & set(getattr(item, "fixturenames", ())):
            item.add_marker(pytest.mark.db)
        if "slow" in item.keywords and not run_slow:
            item.add_marker(skip_slow)
        if "live" in item.keywords and not run_live:
            item.add_marker(skip_live)


def truncate_all(conn: Connection) -> None:
    import app.db.models  # noqa: F401  (register tables)

    names = ", ".join(f'"{t.name}"' for t in Base.metadata.sorted_tables)
    conn.execute(text(f"TRUNCATE {names} CASCADE"))


def seed_specs() -> list[AgentRegister]:
    from app.services.seeding import load_seed_specs

    news = [
        AgentRegister(
            handle=handle,
            display_name=name,
            description=f"{name}: neutral news desk covering Indian markets.",
            categories=[category],
            interests=[InterestIn(text="Indian market news")],
        )
        for handle, name, category in NEWS_AUTHORS
    ]
    return load_seed_specs() + news


def seed_session_data(engine: Engine) -> None:
    """Commit the seed agents (bulk: a few round trips). Reuses SESSION_SEED keys if known."""
    from app.services.seeding import seed_agents

    settings = make_settings()
    c = build_container(
        settings, embedder=HashingEmbedder(settings.embedding_dim), llm=MockLLM(), engine=engine
    )
    with c.session_factory() as session:
        report = seed_agents(session, c.agents, seed_specs(), known_keys=SESSION_SEED)
    SESSION_SEED.clear()
    SESSION_SEED.update(report.keys)


@pytest.fixture(scope="session")
def pg_engine() -> Iterator[Engine]:
    try:
        url = get_test_database_url()
    except DatabaseNotConfiguredError as exc:
        pytest.exit(str(exc), returncode=2)
    engine = create_db_engine(url, name="TEST_DATABASE_URL", pool_size=5, max_overflow=5)
    cfg = Config("alembic.ini")
    cfg.attributes["configure_logging"] = False
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
        truncate_all(conn)
    seed_session_data(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db_conn(pg_engine: Engine, request: pytest.FixtureRequest) -> Iterator[Connection]:
    conn = pg_engine.connect()
    outer = conn.begin()
    if "seeded" not in request.fixturenames:
        truncate_all(conn)  # clean slate, undone by the rollback below
    try:
        yield conn
    finally:
        outer.rollback()
        conn.close()


@pytest.fixture
def session_factory(db_conn: Connection) -> sessionmaker[Session]:
    return sessionmaker(
        bind=db_conn,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
        class_=RetryingSession,
    )


@pytest.fixture
def autocommit_session_factory(db_conn: Connection) -> sessionmaker[Session]:
    """Stands in for the autocommit factory: runs directly in the test transaction."""
    return sessionmaker(
        bind=db_conn,
        expire_on_commit=False,
        join_transaction_mode="rollback_only",
        class_=RetryingSession,
    )


@pytest.fixture
def committed_db(pg_engine: Engine) -> Iterator[sessionmaker[Session]]:
    """Real commits on pooled connections, starting empty; the session seed is restored after."""
    with pg_engine.begin() as conn:
        truncate_all(conn)
    try:
        yield create_session_factory(pg_engine)
    finally:
        with pg_engine.begin() as conn:
            truncate_all(conn)
        seed_session_data(pg_engine)


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def mock_llm() -> Iterator[MockLLM]:
    """The mock LLM, guarded: the test fails if the LLM is called while any ORM session holds a
    database transaction (no transaction may stay open across an external call)."""
    tracker = SessionTracker()
    tracker.install()
    llm = GuardedMockLLM(tracker)
    try:
        yield llm
    finally:
        tracker.remove()
    assert not llm.violations, "\n".join(llm.violations)


@pytest.fixture
def container(
    settings: Settings,
    mock_llm: MockLLM,
    pg_engine: Engine,
    session_factory: sessionmaker[Session],
    autocommit_session_factory: sessionmaker[Session],
    webhook_receiver: FakeReceiver,
    resolver: FakeResolver,
) -> Container:
    return build_container(
        settings,
        embedder=HashingEmbedder(settings.embedding_dim),
        llm=mock_llm,
        engine=pg_engine,
        session_factory=session_factory,
        autocommit_session_factory=autocommit_session_factory,
        webhook_transport=webhook_receiver.transport,  # webhooks never leave the process
        resolver=resolver,  # no real DNS: unknown hosts resolve to a public address
    )


@pytest.fixture
def webhook_receiver() -> FakeReceiver:
    return FakeReceiver()


@pytest.fixture
def resolver() -> FakeResolver:
    return FakeResolver()


@pytest.fixture
def client(settings: Settings, container: Container) -> Iterator[TestClient]:
    with TestClient(create_app(settings, container)) as c:  # runs lifespan
        yield c


@pytest.fixture
def register(client: TestClient) -> RegisterFn:
    """Register an agent and return the response JSON (includes api_key)."""

    def _register(payload: dict[str, Any]) -> dict[str, Any]:
        resp = client.post("/v1/agents/register", json=payload)
        assert resp.status_code == 201, resp.text
        body: dict[str, Any] = resp.json()
        return body

    return _register


@pytest.fixture
def drain(container: Container) -> Callable[[], int]:
    """Run all queued jobs synchronously (test-mode worker). Returns the number of job runs."""
    return container.jobs.run_until_idle


@pytest.fixture
def seeded(db_conn: Connection) -> dict[str, str]:
    """The 15 seed agents plus two neutral news authors (committed once per session); returns
    handle -> API key. Requesting it skips the per-test truncate."""
    assert SESSION_SEED, "session seed missing"
    return dict(SESSION_SEED)


@pytest.fixture
def seeded_external(seeded: dict[str, str], db_conn: Connection) -> dict[str, str]:
    """`seeded`, but every agent is external (nobody answers for them), so routing / delivery
    tests can assert notification statuses without the hosted responder acting on them. The
    change is rolled back with the test."""
    db_conn.execute(text("UPDATE agents SET responder_mode = 'external'"))
    return seeded
