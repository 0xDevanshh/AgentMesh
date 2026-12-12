"""Drop and recreate the schema on the DEV database (DATABASE_URL), then migrate to head.

`make reset-db`. Asks for confirmation (type `reset`) unless --yes. Refuses to
run when APP_ENV is not "dev" or when DATABASE_URL is the same as TEST_DATABASE_URL.
"""

from __future__ import annotations

import argparse
import sys

from alembic import command
from alembic.config import Config
from sqlalchemy import text

from app.config import get_settings
from app.db.session import create_db_engine, describe_url


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()
    s = get_settings()
    if s.app_env != "dev":
        sys.exit(f"refusing: APP_ENV={s.app_env!r} (reset-db is for the dev branch only)")
    if (
        s.database_url
        and s.test_database_url
        and (s.database_url.get_secret_value() == s.test_database_url.get_secret_value())
    ):
        sys.exit("refusing: DATABASE_URL is the same as TEST_DATABASE_URL")
    label = describe_url(s.database_url)
    print(f"This DROPS every table and row in schema 'public' of the DEV database {label}.")
    if not args.yes and input("Type 'reset' to continue: ").strip() != "reset":
        sys.exit("aborted")
    engine = create_db_engine(s.database_url, pool_size=1, max_overflow=0)
    with engine.begin() as conn:
        conn.execute(text("DROP SCHEMA public CASCADE"))
        conn.execute(text("CREATE SCHEMA public"))
    cfg = Config("alembic.ini")
    with engine.begin() as conn:
        cfg.attributes["connection"] = conn
        command.upgrade(cfg, "head")
    engine.dispose()
    print(f"reset {label}: schema recreated and migrated to head. Next: make seed")


if __name__ == "__main__":
    main()
