#!/usr/bin/env bash
# Shared Docker backend build used by start.sh and manual compose runs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COMPOSE_FILE="${COMPOSE_FILE:-$ROOT/build/docker-compose.yml}"
COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-niv-quizzet}"
LOG_FILE="${MTG_LOG_FILE:-$HOME/Library/Logs/Niv-Quizzet.log}"

if [[ -z "${DOCKER_BIN:-}" ]]; then
  for candidate in \
    /usr/local/bin/docker \
    /opt/homebrew/bin/docker \
    /Applications/Docker.app/Contents/Resources/bin/docker \
    docker; do
    if command -v "$candidate" >/dev/null 2>&1; then
      DOCKER_BIN="$(command -v "$candidate")"
      break
    fi
  done
fi
DOCKER_BIN="${DOCKER_BIN:-docker}"

compose_cmd() {
  "$DOCKER_BIN" compose -p "$COMPOSE_PROJECT_NAME" -f "$COMPOSE_FILE" "$@"
}

log() {
  local line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  printf '%s\n' "$line" >>"$LOG_FILE"
  [[ "${MTG_QUIET:-}" == "1" ]] || printf '==> %s\n' "$*"
}

requirements_sha() {
  /usr/bin/shasum -a 256 "$ROOT/scripts/requirements.txt" | awk '{print $1}'
}

dockerfile_sha() {
  /usr/bin/shasum -a 256 "$ROOT/build/Dockerfile" | awk '{print $1}'
}

build_backend_image() {
  local req_sha df_sha build_key
  req_sha="$(requirements_sha)"
  df_sha="$(dockerfile_sha)"
  build_key="${req_sha}-${df_sha}"

  log "Building Docker app image (build_key=${build_key:0:16}...)..."
  if [[ "${MTG_DOCKER_NO_CACHE:-}" == "1" ]]; then
    compose_cmd build --pull --build-arg "BUILD_SHA=${build_key}" app >>"$LOG_FILE" 2>&1
  else
    compose_cmd build --pull --build-arg "BUILD_SHA=${build_key}" app >>"$LOG_FILE" 2>&1
  fi
}

start_backend() {
  build_backend_image
  log "Starting Docker backend (force recreate)..."
  compose_cmd up -d --force-recreate --remove-orphans >>"$LOG_FILE" 2>&1
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  case "${1:-up}" in
    build) build_backend_image ;;
    up|start) start_backend ;;
    *)
      echo "Usage: $0 [build|up]" >&2
      exit 1
      ;;
  esac
fi
