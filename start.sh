#!/usr/bin/env bash
# Flint Launcher — starts flint_qwen35 server and auto-starts the Discord bot if enabled.
# Usage:
#   ./start.sh              Start in foreground (Ctrl+C stops cleanly)
#   ./start.sh --bg         Start detached in background (logs -> /tmp/flint_server.log)
#   ./start.sh --restart    Restart running Flint server (foreground, or combine with --bg)
#   ./start.sh --stop       Stop Flint server and Discord bot
set -euo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$DIR"

PORT="${FLINT_PORT:-8080}"
CTX="${FLINT_CTX:-50000}"
LOG_FILE="/tmp/flint_server.log"
BG=0
RESTART=0
STOP_ONLY=0

for arg in "$@"; do
    case "$arg" in
        --bg|-d)      BG=1 ;;
        --restart|-r) RESTART=1 ;;
        --stop)       STOP_ONLY=1 ;;
        --port=*)     PORT="${arg#*=}" ;;
        --ctx=*)      CTX="${arg#*=}" ;;
        -h|--help)
            sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *)
            echo "Unknown option: $arg (use --help)" >&2
            exit 1
            ;;
    esac
done

stop_all() {
    python3 "$DIR/tools/flint_discord_bot.py" --stop >/dev/null 2>&1 || true
    if pgrep -x flint_qwen35 >/dev/null 2>&1; then
        pkill -x flint_qwen35 || true
        sleep 1
    fi
}

if [[ "$STOP_ONLY" -eq 1 ]]; then
    stop_all
    echo "Flint server and Discord bot stopped."
    exit 0
fi

if [[ "$RESTART" -eq 1 ]]; then
    stop_all
elif pgrep -x flint_qwen35 >/dev/null 2>&1; then
    echo "Flint server is already running (PID $(pgrep -x flint_qwen35 | tr '\n' ' '))."
    echo "Use './start.sh --restart' to restart, or './start.sh --stop' to stop."
    FLINT_BASE_URL="http://127.0.0.1:${PORT}" python3 "$DIR/tools/flint_discord_bot.py" --autostart >/dev/null 2>&1 || true
    exit 0
fi

if [[ ! -x "$DIR/flint_qwen35" ]]; then
    echo "Error: $DIR/flint_qwen35 not found or not executable. Run 'make flint_qwen35' first." >&2
    exit 1
fi

LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") {print $(i+1); exit}}' || true)"

wait_and_autostart_bot() {
    for _ in $(seq 1 60); do
        if curl -sf "http://127.0.0.1:${PORT}/api/status" >/dev/null 2>&1; then
            echo ""
            echo "Flint is ready!"
            echo "  Local : http://127.0.0.1:${PORT}/"
            if [[ -n "$LAN_IP" ]]; then
                echo "  LAN   : http://${LAN_IP}:${PORT}/"
            fi
            BOT_RES="$(FLINT_BASE_URL="http://127.0.0.1:${PORT}" python3 "$DIR/tools/flint_discord_bot.py" --autostart 2>/dev/null || true)"
            if echo "$BOT_RES" | grep -q '"started": true'; then
                echo "  Discord: auto-started (enabled in discord_config.json)"
            else
                echo "  Discord: off (enable in WebUI -> Discord Bot)"
            fi
            echo ""
            return 0
        fi
        sleep 0.5
    done
    echo "Warning: Flint server did not respond on port ${PORT} within 30s." >&2
    return 1
}

if [[ "$BG" -eq 1 ]]; then
    setsid "$DIR/flint_qwen35" --serve "$PORT" --ctx "$CTX" </dev/null >"$LOG_FILE" 2>&1 &
    SERVER_PID=$!
    echo "Starting Flint in background (PID $SERVER_PID, logs: $LOG_FILE)..."
    wait_and_autostart_bot
    exit 0
fi

# Foreground mode: start server, run readiness + bot autostart in parallel, clean up on Ctrl+C
"$DIR/flint_qwen35" --serve "$PORT" --ctx "$CTX" &
SERVER_PID=$!

cleanup() {
    echo ""
    echo "Shutting down Flint..."
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
}
trap cleanup INT TERM

wait_and_autostart_bot &
wait "$SERVER_PID"
