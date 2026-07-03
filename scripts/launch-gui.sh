#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_FILE="${MTG_LOG_FILE:-$HOME/Library/Logs/Niv-Quizzet.log}"

log() {
  local line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  printf '%s\n' "$line" >>"$LOG_FILE"
  [[ "${MTG_QUIET:-}" == "1" ]] || printf '==> %s\n' "$*"
}

export MTG_PROJECT_ROOT="$ROOT"
export PYTHONPATH="$ROOT"
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"

if [[ -f "$ROOT/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ROOT/.env"
  set +a
fi

python_bin="${MTG_PYTHON:-}"
if [[ -z "$python_bin" || ! -x "$python_bin" ]]; then
  if [[ -x /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13 ]]; then
    python_bin="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13"
  elif command -v python3 >/dev/null 2>&1; then
    python_bin="$(command -v python3)"
  else
    log "ERROR: No python3 found for GUI launcher"
    exit 1
  fi
fi

log "Shortcut launcher: opening GUI only (no Docker rebuild)"
if [[ "$(uname -m)" == "arm64" ]]; then
  exec /usr/bin/arch -arm64 "$python_bin" "$ROOT/app.py" >>"$LOG_FILE" 2>&1
else
  exec "$python_bin" "$ROOT/app.py" >>"$LOG_FILE" 2>&1
fi
