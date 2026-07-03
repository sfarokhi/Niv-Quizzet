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

mtg_docker_build() {
  "$ROOT/scripts/docker-build.sh" up
}

mtg_mac_audio() {
  local py="${1:-/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13}"
  "$ROOT/scripts/install-mac-audio.sh" "$py"
}
