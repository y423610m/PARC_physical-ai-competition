#!/usr/bin/env bash
# 提出 zip を本番同等の Docker コンテナでエンドツーエンド検証する
# （unzip → pip install → サーバー起動 → Track1 評価。pixi run docker-eval から呼ばれる）。
#
#   bash docker_eval.sh                                  # 既定: submission-latest.zip, 2 エピソード
#   bash docker_eval.sh submission_20260804_104153.zip   # zip を指定
#   bash docker_eval.sh --n-episodes 1                   # 引数は evaluate.py へ渡る
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

ZIP="submission-latest.zip"
if [ $# -ge 1 ] && [ -f "$1" ]; then
    ZIP="$1"
    shift
fi
# シンボリックリンクはマウントできないため実体パスに解決する
ZIP="$(readlink -f "$ZIP")"
test -f "$ZIP" || { echo "[docker-eval] zip が見つかりません: $ZIP"; exit 1; }

if [ $# -eq 0 ]; then
    set -- --n-episodes 2
fi

echo "[docker-eval] イメージをビルド（キャッシュ済みなら数秒）"
docker build -t parc2026 ../PARC2026_pre

echo "[docker-eval] コンテナ内で評価: $(basename "$ZIP") $*"
docker run --rm -v "$ZIP":/sub.zip:ro parc2026 \
    python evaluate.py /sub.zip "$@"
