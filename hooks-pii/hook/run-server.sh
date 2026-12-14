#!/usr/bin/env bash
# Start one PII server mode in an isolated uv environment containing only that
# mode's requirements. The server itself deliberately has no global PEP 723 list.

set -euo pipefail

MODE="${1:-}"
if [ -z "$MODE" ]; then
    echo "usage: run-server.sh <tagger|openai|redact|redact-torch|rules> [server.py] [server arguments...]" >&2
    exit 2
fi
shift

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ -f "$SCRIPT_DIR/server.py" ]; then
    DEFAULT_SERVER="$SCRIPT_DIR/server.py"
    REQUIREMENTS_DIR="$SCRIPT_DIR"
else
    DEFAULT_SERVER="$SCRIPT_DIR/../server/server.py"
    REQUIREMENTS_DIR="$SCRIPT_DIR/../server"
fi
SERVER_SCRIPT="${PII_SERVER_SCRIPT:-$DEFAULT_SERVER}"
if [ -f "${1:-}" ]; then
    SERVER_SCRIPT="$1"
    shift
fi

case "$MODE" in
    rules)
        exec python3 "$SERVER_SCRIPT" --mode "$MODE" "$@"
        ;;
    tagger|openai|redact|redact-torch)
        REQUIREMENTS="$REQUIREMENTS_DIR/requirements-$MODE.txt"
        if [ ! -f "$REQUIREMENTS" ]; then
            echo "run-server.sh: requirements file not found: $REQUIREMENTS" >&2
            exit 1
        fi
        # A long-lived server must not hold uv's cache lock, or `uv cache prune` waits
        # forever. Keep one venv per mode outside the cache and reuse it. Core ML
        # bindings ship for Python 3.13 at most; resync only when the requirements
        # file changes.
        VENV="${PII_VENV_DIR:-$HOME/.local/share/pii}/venv-$MODE"
        STAMP="$VENV/.requirements.sha256"
        mkdir -p "$(dirname "$VENV")" "$VENV"
        if command -v shasum >/dev/null 2>&1; then
            WANT="$(shasum -a 256 "$REQUIREMENTS" | awk '{print $1}')"
        else
            WANT="$(sha256sum "$REQUIREMENTS" | awk '{print $1}')"
        fi
        if [ ! -x "$VENV/bin/python" ]; then
            uv venv --python '>=3.11,<3.14' "$VENV" >&2
        fi
        if [ "$(cat "$STAMP" 2>/dev/null)" != "$WANT" ]; then
            uv pip install --python "$VENV/bin/python" -r "$REQUIREMENTS" >&2
            printf '%s\n' "$WANT" > "$STAMP"
        fi
        exec "$VENV/bin/python" "$SERVER_SCRIPT" --mode "$MODE" "$@"
        ;;
    *)
        echo "run-server.sh: unknown mode '$MODE'" >&2
        exit 2
        ;;
esac
