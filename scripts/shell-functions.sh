#!/usr/bin/env bash

# Source this file:
#   source /path/to/niv-quizzet/scripts/shell-functions.sh

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mtg_psql() {
  local user="${POSTGRES_USER:-mtg}"
  local db="${POSTGRES_DB:-mtg}"
  docker compose -f "$ROOT/build/docker-compose.yml" exec db psql -U "$user" -d "$db"
}

download_models() {
  "$ROOT/scripts/download_models.sh"
}

mtg_start() {
  "$ROOT/scripts/start.sh"
}

mtg_install() {
  "$ROOT/scripts/start.sh" --install
}
