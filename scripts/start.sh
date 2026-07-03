#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

API_URL="${MTG_API_URL:-http://localhost:8080}"
API_PORT="${API_PORT:-8080}"
COMPOSE_FILE="$ROOT/build/docker-compose.yml"
COMPOSE_PROJECT_NAME="${COMPOSE_PROJECT_NAME:-niv-quizzet}"
DB_CONTAINER="${MTG_DB_CONTAINER:-mtg-db}"
API_CONTAINER="${MTG_API_CONTAINER:-mtg-app}"
APP_NAME="Niv-Quizzet"
APP_STAGING="$ROOT/build/${APP_NAME}.app"
INSTALL_TARGET="/Applications/${APP_NAME}.app"
LOG_FILE="${MTG_LOG_FILE:-$HOME/Library/Logs/Niv-Quizzet.log}"
ICON_SOURCE="$ROOT/app-visual.png"

setup_mac_path() {
  export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
  export PATH="/Applications/Docker.app/Contents/Resources/bin:${PATH}"
}

resolve_docker() {
  if [[ -n "${DOCKER_BIN:-}" && -x "$DOCKER_BIN" ]]; then
    return 0
  fi
  local candidate
  for candidate in \
    /usr/local/bin/docker \
    /opt/homebrew/bin/docker \
    /Applications/Docker.app/Contents/Resources/bin/docker \
    docker; do
    if command -v "$candidate" >/dev/null 2>&1; then
      DOCKER_BIN="$(command -v "$candidate")"
      export DOCKER_BIN
      return 0
    fi
  done
  return 1
}

log() {
  local line="[$(date '+%Y-%m-%d %H:%M:%S')] $*"
  printf '%s\n' "$line" >>"$LOG_FILE"
  [[ "${MTG_QUIET:-}" == "1" ]] || printf '==> %s\n' "$*"
}

die() {
  log "ERROR: $*"
  if [[ "${MTG_QUIET:-}" == "1" ]]; then
    /usr/bin/osascript -e "display alert \"Niv-Quizzet\" message \"$*\" as critical" >/dev/null 2>&1 || true
  else
    printf 'ERROR: %s\n' "$*" >&2
  fi
  exit 1
}

run_native_python() {
  local python_bin="$1"
  shift
  if [[ "$(uname -m)" == "arm64" ]]; then
    /usr/bin/arch -arm64 "$python_bin" "$@"
  else
    "$python_bin" "$@"
  fi
}

python_supports_gui() {
  local py="$1"
  [[ "$py" == "/usr/bin/python3" ]] && return 1
  [[ "$py" == "/Library/Developer/CommandLineTools/"* ]] && return 1
  run_native_python "$py" -c "import tkinter" >/dev/null 2>&1
}

find_python_with_tk() {
  local candidates=()
  if [[ -n "${MTG_PYTHON:-}" ]]; then
    candidates+=("$MTG_PYTHON")
  fi
  candidates+=(
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13
    /usr/local/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.13/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.12/bin/python3
    /Library/Frameworks/Python.framework/Versions/3.11/bin/python3
    /opt/homebrew/bin/python3.13
    /opt/homebrew/bin/python3.12
    /opt/homebrew/bin/python3.11
  )

  local py
  for py in "${candidates[@]}"; do
    [[ -x "$py" ]] || command -v "$py" >/dev/null 2>&1 || continue
    if python_supports_gui "$py"; then
      printf '%s\n' "$py"
      return 0
    fi
  done
  return 1
}

load_env() {
  if [[ -f "$ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$ROOT/.env"
    set +a
  fi
}

ensure_env_file() {
  local env_file="$ROOT/.env"
  local example_file="$ROOT/.env.example"

  if [[ -f "$env_file" ]]; then
    return 0
  fi

  if [[ -f "$example_file" ]]; then
    cp "$example_file" "$env_file"
    log "Created .env from .env.example (edit as needed)"
    return 0
  fi

  die "Missing .env and .env.example. Restore .env.example in the project root."
}

ensure_docker() {
  resolve_docker || die "Docker CLI not found. Install Docker Desktop."

  if "$DOCKER_BIN" info >/dev/null 2>&1; then
    log "Docker is running"
    return 0
  fi

  log "Starting Docker Desktop..."
  /usr/bin/open -a Docker >/dev/null 2>&1 || die "Could not open Docker Desktop."

  local attempt
  for attempt in $(seq 1 60); do
    if "$DOCKER_BIN" info >/dev/null 2>&1; then
      log "Docker is ready"
      return 0
    fi
    sleep 2
  done

  die "Docker did not become ready within 2 minutes."
}

container_running() {
  "$DOCKER_BIN" inspect -f '{{.State.Running}}' "$1" 2>/dev/null | grep -qi true
}

container_exists() {
  "$DOCKER_BIN" inspect "$1" >/dev/null 2>&1
}

compose_cmd() {
  "$DOCKER_BIN" compose -p "$COMPOSE_PROJECT_NAME" -f "$COMPOSE_FILE" "$@"
}

reconcile_backend_containers() {
  local name
  for name in "$DB_CONTAINER" "$API_CONTAINER"; do
    if container_exists "$name" && ! container_running "$name"; then
      log "Starting stopped container ${name}..."
      if ! "$DOCKER_BIN" start "$name" >>"$LOG_FILE" 2>&1; then
        log "Removing stale container ${name}..."
        "$DOCKER_BIN" rm -f "$name" >>"$LOG_FILE" 2>&1 || true
      fi
    fi
  done
}

api_healthy() {
  /usr/bin/curl -fsS "${API_URL}/health" >/dev/null 2>&1
}

ensure_backend() {
  ensure_docker
  [[ -f "$COMPOSE_FILE" ]] || die "Missing compose file: $COMPOSE_FILE"

  reconcile_backend_containers

  # shellcheck disable=SC1091
  source "$ROOT/scripts/docker-build.sh"
  if ! start_backend >>"$LOG_FILE" 2>&1; then
    log "Compose failed; removing stale containers and retrying..."
    "$DOCKER_BIN" rm -f "$DB_CONTAINER" "$API_CONTAINER" >>"$LOG_FILE" 2>&1 || true
    start_backend >>"$LOG_FILE" 2>&1 || die "Docker compose failed. See $LOG_FILE"
  fi

  log "Waiting for API at ${API_URL}..."
  local attempt
  for attempt in $(seq 1 120); do
    if api_healthy && container_running "$DB_CONTAINER" && container_running "$API_CONTAINER"; then
      log "Backend ready"
      return 0
    fi
    sleep 2
  done

  die "API did not become healthy. See $LOG_FILE"
}

install_mac_deps() {
  # shellcheck disable=SC1091
  source "$ROOT/scripts/install-mac-audio.sh"
  install_mac_audio_deps "$1"
}

write_app_icon() {
  local resources_dir="$1"
  [[ -f "$ICON_SOURCE" ]] || die "Missing app icon source: $ICON_SOURCE"

  local iconset_dir
  iconset_dir="$(mktemp -d)/AppIcon.iconset"
  mkdir -p "$iconset_dir"

  /usr/bin/sips -z 16 16 "$ICON_SOURCE" --out "$iconset_dir/icon_16x16.png" >/dev/null
  /usr/bin/sips -z 32 32 "$ICON_SOURCE" --out "$iconset_dir/icon_16x16@2x.png" >/dev/null
  /usr/bin/sips -z 32 32 "$ICON_SOURCE" --out "$iconset_dir/icon_32x32.png" >/dev/null
  /usr/bin/sips -z 64 64 "$ICON_SOURCE" --out "$iconset_dir/icon_32x32@2x.png" >/dev/null
  /usr/bin/sips -z 128 128 "$ICON_SOURCE" --out "$iconset_dir/icon_128x128.png" >/dev/null
  /usr/bin/sips -z 256 256 "$ICON_SOURCE" --out "$iconset_dir/icon_128x128@2x.png" >/dev/null
  /usr/bin/sips -z 256 256 "$ICON_SOURCE" --out "$iconset_dir/icon_256x256.png" >/dev/null
  /usr/bin/sips -z 512 512 "$ICON_SOURCE" --out "$iconset_dir/icon_256x256@2x.png" >/dev/null
  /usr/bin/sips -z 512 512 "$ICON_SOURCE" --out "$iconset_dir/icon_512x512.png" >/dev/null
  /usr/bin/sips -z 1024 1024 "$ICON_SOURCE" --out "$iconset_dir/icon_512x512@2x.png" >/dev/null

  /usr/bin/iconutil -c icns "$iconset_dir" -o "$resources_dir/AppIcon.icns"
  rm -rf "$(dirname "$iconset_dir")"
}

write_app_bundle() {
  local python_bin
  python_bin="$(find_python_with_tk)" || python_bin="/usr/local/bin/python3"

  mkdir -p "$APP_STAGING/Contents/MacOS" "$APP_STAGING/Contents/Resources"
  rm -f "$APP_STAGING/Contents/MacOS/"*
  write_app_icon "$APP_STAGING/Contents/Resources"

  cat > "$APP_STAGING/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>en</string>
  <key>CFBundleDisplayName</key>
  <string>${APP_NAME}</string>
  <key>CFBundleExecutable</key>
  <string>launcher</string>
  <key>CFBundleIconFile</key>
  <string>AppIcon</string>
  <key>CFBundleIdentifier</key>
  <string>com.nivquizzet.app</string>
  <key>CFBundleName</key>
  <string>${APP_NAME}</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSHighResolutionCapable</key>
  <true/>
  <key>LSRequiresNativeExecution</key>
  <true/>
</dict>
</plist>
EOF

  cat > "$APP_STAGING/Contents/MacOS/launcher" <<EOF
#!/usr/bin/env bash
export MTG_PROJECT_ROOT="$ROOT"
export MTG_PYTHON="$python_bin"
export MTG_QUIET=1
export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:\${PATH:-}"
export PATH="/Applications/Docker.app/Contents/Resources/bin:\${PATH}"
if [[ "\$(uname -m)" == "arm64" ]]; then
  exec /usr/bin/arch -arm64 "$ROOT/scripts/launch-gui.sh"
else
  exec "$ROOT/scripts/launch-gui.sh"
fi
EOF
  chmod +x "$APP_STAGING/Contents/MacOS/launcher"
}

install_app() {
  write_app_bundle
  rm -rf "$INSTALL_TARGET" "/Applications/MTG Rules Judge.app" "$ROOT/dist/${APP_NAME}.app"
  cp -R "$APP_STAGING" "$INSTALL_TARGET"
  rm -rf "$APP_STAGING"
  log "Installed ${INSTALL_TARGET}"
  log "Open from Launchpad or Dock: ${APP_NAME}"
}

launch_gui() {
  local python_bin="$1"
  export MTG_PROJECT_ROOT="$ROOT"
  export MTG_API_URL="$API_URL"
  export API_PORT="$API_PORT"
  export PYTHONPATH="$ROOT"
  log "Launching GUI with ${python_bin} (native $(uname -m))"
  if [[ "$(uname -m)" == "arm64" ]]; then
    exec /usr/bin/arch -arm64 "$python_bin" "$ROOT/app.py" >>"$LOG_FILE" 2>&1
  else
    exec "$python_bin" "$ROOT/app.py" >>"$LOG_FILE" 2>&1
  fi
}

main() {
  setup_mac_path
  if [[ "${MTG_QUIET:-}" == "1" ]]; then
    log "start.sh begin (ROOT=$ROOT)"
  else
    : >"$LOG_FILE"
    log "start.sh begin (ROOT=$ROOT)"
  fi

  case "${1:-}" in
    --install)
      local python_bin
      python_bin="$(find_python_with_tk)" || die \
        "No Python with tkinter found. Install Python from python.org (includes tkinter), then run: ./scripts/start.sh --install"
      install_mac_deps "$python_bin"
      install_app
      return 0
      ;;
    --help|-h)
      cat <<EOF
Usage:
  ./scripts/start.sh            Start backend (if needed) and open the GUI
  ./scripts/start.sh --install  Install "${APP_NAME}" to /Applications
  ./scripts/launch-gui.sh       Open GUI only (no backend rebuild)
  ./scripts/docker-build.sh     Build/recreate Docker backend (same as start.sh)
  ./scripts/install-mac-audio.sh /path/to/python3  Reinstall microphone deps

Logs: ${LOG_FILE}
EOF
      return 0
      ;;
  esac

  # Stale dev bundle duplicates Launchpad entry for /Applications copy
  [[ -d "$ROOT/dist/${APP_NAME}.app" ]] && rm -rf "$ROOT/dist/${APP_NAME}.app"

  local python_bin
  python_bin="$(find_python_with_tk)" || die \
    "No Python with tkinter found. Install Python from python.org (includes tkinter), then run: ./scripts/start.sh --install"

  load_env
  install_mac_deps "$python_bin"
  ensure_env_file
  load_env
  ensure_backend
  launch_gui "$python_bin"
}

main "$@"
