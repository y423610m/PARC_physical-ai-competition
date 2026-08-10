#!/usr/bin/env bash
# policy_server を起動して Track1 評価を回す（pixi run eval から呼ばれる）。
#
#   bash eval.sh                          # 既定: --n-episodes 2 --max-steps 600
#   bash eval.sh --n-episodes 5           # 引数はそのまま pipeline へ渡る
#   PORT=8001 bash eval.sh                # ポート変更
#
# 既に port $PORT でサーバーが動いていればそれを使い、
# 自分で起動した場合は終了時に停止する。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT="${PORT:-8000}"
SERVER_LOG="${SERVER_LOG:-/tmp/policy_server_eval.log}"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[eval] policy_server (PID=$SERVER_PID) を停止"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
    echo "[eval] 既存のサーバー (port $PORT) を利用する"
else
    echo "[eval] policy_server を起動 (port $PORT, log: $SERVER_LOG)"
    uv run policy_server.py --port "$PORT" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 120); do
        if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[eval] サーバーの起動に失敗:"
            tail -20 "$SERVER_LOG"
            exit 1
        fi
        sleep 2
    done
    if ! curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
        echo "[eval] サーバーが 240 秒以内に起動しなかった:"
        tail -20 "$SERVER_LOG"
        exit 1
    fi
fi

if [ $# -eq 0 ]; then
    set -- --n-episodes 2 --max-steps 600
fi

# shellcheck disable=SC1091
source ../PARC2026_pre/env.sh
cd ../PARC2026_pre
python -m pipeline --server-url "http://localhost:$PORT" --track track1 "$@"
