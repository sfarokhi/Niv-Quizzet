#!/usr/bin/env bash
# Reproducible native arm64 install for microphone capture (cffi + sounddevice).
# Usage: source from start.sh, or: ./scripts/install-mac-audio.sh /path/to/python3

set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
MAC_AUDIO_REQUIREMENTS="${MAC_AUDIO_REQUIREMENTS:-$ROOT/scripts/requirements-mac.txt}"
MAC_CFFI_VERSION="${MAC_CFFI_VERSION:-2.0.0}"
MAC_SOUNDDEVICE_VERSION="${MAC_SOUNDDEVICE_VERSION:-0.5.5}"

mac_audio_python() {
  local python_bin="$1"
  shift
  if [[ "$(uname -m)" == "arm64" ]]; then
    /usr/bin/arch -arm64 "$python_bin" "$@"
  else
    "$python_bin" "$@"
  fi
}

mac_audio_setup_env() {
  export PATH="/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:${PATH:-}"
  if [[ "$(uname -m)" == "arm64" && -d /opt/homebrew/opt/portaudio ]]; then
    export PKG_CONFIG_PATH="/opt/homebrew/opt/portaudio/lib/pkgconfig:${PKG_CONFIG_PATH:-}"
    export LIBRARY_PATH="/opt/homebrew/opt/portaudio/lib:${LIBRARY_PATH:-}"
    export CPATH="/opt/homebrew/opt/portaudio/include:${CPATH:-}"
  fi
}

ensure_portaudio() {
  [[ "$(uname -m)" == "arm64" ]] || return 0
  if [[ -f /opt/homebrew/lib/libportaudio.dylib ]]; then
    return 0
  fi
  local brew_bin="/opt/homebrew/bin/brew"
  [[ -x "$brew_bin" ]] || return 0
  log "Installing PortAudio (required for microphone)..."
  "$brew_bin" install portaudio >>"$LOG_FILE" 2>&1 || \
    log "WARNING: brew install portaudio failed; microphone may not work"
}

mac_audio_deps_ok() {
  local python_bin="$1"
  mac_audio_python "$python_bin" -c "
import platform
import subprocess
import sys

import sounddevice as sd

def extension_ok(path: str) -> bool:
    if not path:
        return True
    info = subprocess.check_output(['/usr/bin/file', path], text=True)
    if platform.machine() != 'arm64':
        return True
    if 'x86_64' in info and 'arm64' not in info:
        return False
    return True

if sys.platform == 'darwin' and platform.machine() == 'arm64':
    import _cffi_backend

    if not extension_ok(_cffi_backend.__file__):
        sys.exit(1)

sd.check_input_settings(samplerate=16000, channels=1, dtype='float32')
sd.query_devices()
" >>"$LOG_FILE" 2>&1
}

install_mac_audio_deps() {
  local python_bin="$1"
  ensure_portaudio
  mac_audio_setup_env

  if [[ "${MTG_MAC_AUDIO_ALWAYS_REBUILD:-1}" == "1" ]] || ! mac_audio_deps_ok "$python_bin"; then
    log "Installing macOS audio dependencies (native $(uname -m), pinned rebuild)..."
    mac_audio_python "$python_bin" -m pip install -q --upgrade pip >>"$LOG_FILE" 2>&1

    if [[ "$(uname -m)" == "arm64" ]]; then
      mac_audio_python "$python_bin" -m pip uninstall -y sounddevice cffi >>"$LOG_FILE" 2>&1 || true
      ARCHFLAGS="-arch arm64" mac_audio_python "$python_bin" -m pip install -q --no-cache-dir --force-reinstall \
        "cffi==${MAC_CFFI_VERSION}" >>"$LOG_FILE" 2>&1
      ARCHFLAGS="-arch arm64" mac_audio_python "$python_bin" -m pip install -q --no-cache-dir --force-reinstall \
        "sounddevice==${MAC_SOUNDDEVICE_VERSION}" >>"$LOG_FILE" 2>&1
      mac_audio_python "$python_bin" -m pip install -q --no-cache-dir --force-reinstall \
        python-dotenv >>"$LOG_FILE" 2>&1
    else
      mac_audio_python "$python_bin" -m pip install -q --no-cache-dir --force-reinstall \
        -r "$MAC_AUDIO_REQUIREMENTS" >>"$LOG_FILE" 2>&1
    fi
  else
    log "macOS audio dependencies OK (native $(uname -m))"
    return 0
  fi

  mac_audio_deps_ok "$python_bin" || die "Failed to install native audio dependencies. See $LOG_FILE"
  log "macOS audio dependencies installed"
}

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  LOG_FILE="${MTG_LOG_FILE:-$HOME/Library/Logs/Niv-Quizzet.log}"
  log() { printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*" | tee -a "$LOG_FILE"; }
  die() { log "ERROR: $*"; exit 1; }
  [[ $# -eq 1 ]] || die "Usage: $0 /path/to/python3"
  install_mac_audio_deps "$1"
fi
