#!/usr/bin/env bash
# policy_server を起動してロールアウトを可視化する（pixi run viz から呼ばれる）。
#
#   bash viz.sh                                   # 既定: 最初のタスクを 1 エピソード
#   bash viz.sh --task <task_id> --episodes 3     # 引数はそのまま visualize.py へ渡る
#   MODEL_DIR=$PWD/outputs/base_model bash viz.sh # ベースモデル等、別の重みで可視化
#   PORT=8001 bash viz.sh                         # ポート変更
#
# 既に port $PORT でサーバーが動いていればそれを使い、
# 自分で起動した場合は終了時に停止する。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PORT="${PORT:-8000}"
SERVER_LOG="${SERVER_LOG:-/tmp/policy_server_viz.log}"
SERVER_PID=""

cleanup() {
    if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[viz] policy_server (PID=$SERVER_PID) を停止"
        kill "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
    echo "[viz] 既存のサーバー (port $PORT) を利用する"
else
    if [ -n "${MODEL_DIR:-}" ]; then
        echo "[viz] policy_server を起動 (port $PORT, MODEL_DIR=$MODEL_DIR)"
    else
        echo "[viz] policy_server を起動 (port $PORT, 既定の model_weights/model)"
    fi
    uv run policy_server.py --port "$PORT" > "$SERVER_LOG" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 120); do
        if curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
            break
        fi
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "[viz] サーバーの起動に失敗:"
            tail -20 "$SERVER_LOG"
            exit 1
        fi
        sleep 2
    done
    if ! curl -sf "http://localhost:$PORT/health" >/dev/null 2>&1; then
        echo "[viz] サーバーが 240 秒以内に起動しなかった:"
        tail -20 "$SERVER_LOG"
        exit 1
    fi
fi

# shellcheck disable=SC1091
source ../PARC2026_pre/env.sh
python visualize.py --server-url "http://localhost:$PORT" "$@"
