#!/bin/sh
# Container entrypoint: migrate, then serve with ONE worker process. The job worker runs inside
# that process (asyncio), and on startup it re-queues jobs left `running` by a restart or by the
# free tier putting the service to sleep (app/main.py lifespan -> JobQueue.recover_stale).
set -e
alembic upgrade head
exec uvicorn app.main:create_app --factory \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --workers 1 --no-server-header --timeout-graceful-shutdown 20
