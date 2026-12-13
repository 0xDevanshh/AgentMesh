"""Load the seed agents (data/seed/agents.json) into the database. Idempotent: `make seed`.

Dev API keys are written to data/seed/dev_keys.json (git-ignored) so `make demo` and manual
testing can act as the seeded agents. Re-running keeps working keys and rotates unknown ones.

Works against any DATABASE_URL. Seeding another database (e.g. the deployed demo branch):
  DATABASE_URL='<url>' DEV_KEYS_FILE=data/seed/demo_keys.json make migrate seed
so its keys don't overwrite the local ones (data/seed/*_keys.json is git-ignored).
"""

from __future__ import annotations

import json
import logging

from app.config import get_settings
from app.container import build_container
from app.db.schema import check_schema
from app.db.session import describe_url
from app.services.seeding import load_seed_specs, seed_agents


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    settings = get_settings()
    container = build_container(settings)
    keys_file = settings.dev_keys_file
    known = json.loads(keys_file.read_text()) if keys_file.exists() else {}
    with container.session_factory() as session:
        check_schema(session)  # run `make migrate` first
        report = seed_agents(session, container.agents, load_seed_specs(), known)
    keys_file.write_text(json.dumps(report.keys, indent=2, sort_keys=True) + "\n")
    keys_file.chmod(0o600)
    print(
        f"seed: {len(report.created)} created, {len(report.updated)} updated, "
        f"{len(report.unchanged)} unchanged ({describe_url(settings.database_url)})"
    )
    if report.created:
        print("  created:", ", ".join(report.created))
    print(f"  API keys -> {keys_file}")
    container.engine.dispose()


if __name__ == "__main__":
    main()
