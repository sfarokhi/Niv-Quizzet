#!/usr/bin/env sh
set -e

export PYTHONPATH="${PYTHONPATH:-/app}"

echo "Waiting for PostgreSQL..."
python - <<'PY'
import os
import time

from src.database import get_db

retries = int(os.getenv("DB_WAIT_RETRIES", "60"))
for i in range(retries):
    try:
        conn = get_db()
        conn.close()
        print("PostgreSQL ready.")
        break
    except Exception as exc:
        print(f"Waiting for PostgreSQL attempt {i+1}/{retries}: {exc}")
        time.sleep(2)
else:
    raise SystemExit("Database is not reachable.")
PY

echo "Initializing database schema..."
python - <<'PY'
from src.database import DatabaseBuilder, get_db

conn = get_db()
try:
    DatabaseBuilder(conn).initialize_tables()
finally:
    conn.close()
print("Schema ready.")
PY

APP_MODE="${APP_MODE:-api}"

case "$APP_MODE" in
  api)
    echo "Starting Niv-Quizzet API server..."
    python -m src.api &
    API_PID=$!

    echo "Bootstrapping data and embeddings (continues in background on first run)..."
    python -m src.database bootstrap \
      --data-dir "${DATA_DIR:-/data}" \
      --oracle-cards-file "${ORACLE_CARDS_FILE:-oracle-cards-20260701210246.jsonl}" \
      --unique-artwork-file "${UNIQUE_ARTWORK_FILE:-unique-artwork-20260701210420.jsonl}" \
      --rulings-file "${RULINGS_FILE:-rulings-20260701210038.jsonl}" \
      ${EMBEDDING_LIMIT:+--embedding-limit "$EMBEDDING_LIMIT"} || {
        kill "$API_PID" 2>/dev/null || true
        exit 1
      }

    wait "$API_PID"
    ;;
  cli)
    echo "Starting CLI audio loop..."
    exec python -m src.agent run
    ;;
  bootstrap|headless)
    echo "Bootstrapping database..."
    python -m src.database bootstrap \
      --data-dir "${DATA_DIR:-/data}" \
      --oracle-cards-file "${ORACLE_CARDS_FILE:-oracle-cards-20260701210246.jsonl}" \
      --unique-artwork-file "${UNIQUE_ARTWORK_FILE:-unique-artwork-20260701210420.jsonl}" \
      --rulings-file "${RULINGS_FILE:-rulings-20260701210038.jsonl}" \
      ${EMBEDDING_LIMIT:+--embedding-limit "$EMBEDDING_LIMIT"}
    echo "Database bootstrap complete."
    echo "Run on macOS: ./scripts/start.sh"
    exec tail -f /dev/null
    ;;
  *)
    echo "Unknown APP_MODE=$APP_MODE (expected api, cli, or bootstrap)."
    exit 1
    ;;
esac
