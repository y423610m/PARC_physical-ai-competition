#!/usr/bin/env bash
# policy_server を起動してロールアウト収集を回す（pixi run collect から呼ばれる）。
#
#   bash collect.sh                              # 既定: 3 スイート × 各タスク 10 エピソード
#   bash collect.sh --episodes-per-task 20       # 引数は collect.py へ渡る
#   MODEL_DIR=... bash collect.sh                # 別の重みで収集
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT="${PORT:-8000}"
SERVER_LOG="${SERVER_LOG:-/tmp/policy_server_collect.log}"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[collect] policy_server (PID=$SERVER_PID) を停止"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
    echo "[collect] 既存のサーバー (port $PORT) を利用する"
else
    echo "[collect] policy_server を起動 (port $PORT, MODEL_DIR=${MODEL_DIR:-既定})"
    uv run policy_server.py --port "$PORT" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 120); do
        curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1 && break
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[collect] サーバーの起動に失敗:"; tail -20 "$SERVER_LOG"; exit 1
        fi
        sleep 2
    done
    if ! curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
        echo "[collect] サーバーが 240 秒以内に起動しなかった:"; tail -20 "$SERVER_LOG"; exit 1
    fi
fi

# shellcheck disable=SC1091
source ../PARC2026_pre/env.sh
python collect.py --server-url "http://localhost:$PORT" "$@"
