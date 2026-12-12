"""Load the seed agents (data/seed/agents.json) into the database. Idempotent: `make seed`.

Dev API keys are written to data/seed/dev_keys.json (git-ignored) so `make demo` and manual
testing can act as the seeded agents. Re-running keeps working keys and rotates unknown ones.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import get_settings
from app.container import build_container
from app.db.schema import check_schema
from app.db.session import describe_url
from app.services.seeding import load_seed_specs, seed_agents

KEYS_FILE = Path(__file__).resolve().parents[1] / "data" / "seed" / "dev_keys.json"


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    container = build_container(settings)
    known = json.loads(KEYS_FILE.read_text()) if KEYS_FILE.exists() else {}
    with container.session_factory() as session:
        check_schema(session)  # run `make migrate` first
        report = seed_agents(session, container.agents, load_seed_specs(), known)
    KEYS_FILE.write_text(json.dumps(report.keys, indent=2, sort_keys=True) + "\n")
    KEYS_FILE.chmod(0o600)
    print(
        f"seed: {len(report.created)} created, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged ({describe_url(settings.database_url)})"
    )
    if report.created:
        print("  created:", ", ".join(report.created))
    print(f"  dev API keys -> {KEYS_FILE}")
    container.engine.dispose()


if __name__ == "__main__":
    main()
