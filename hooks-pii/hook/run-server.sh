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
        # Core ML bindings ship for Python 3.13 at most; on 3.14 tagger mode loses
        # the Neural Engine. --no-project keeps uv from reading a pyproject outside
        # the install, and the mode's own requirements keep torch out of tagger.
        exec uv run --no-project --python '>=3.11,<3.14' \
            --with-requirements "$REQUIREMENTS" \
            "$SERVER_SCRIPT" --mode "$MODE" "$@"
        ;;
    *)
        echo "run-server.sh: unknown mode '$MODE'" >&2
        exit 2
        ;;
esac
