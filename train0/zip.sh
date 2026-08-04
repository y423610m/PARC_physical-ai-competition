#!/usr/bin/env bash
# 提出 zip を作成する（pixi run zip から呼ばれる）。
# 古い zip は消さず、タイムスタンプ付きで作成する。
# submission-latest.zip は最新版へのシンボリックリンク。
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

OUT="submission_$(date +%Y%m%d_%H%M%S).zip"

# 採点サンドボックスは root で unzip し、権限を落としたユーザーでサーバーを
# 起動する。0600 のファイル（save_pretrained の出力等）が混ざると 0 点になるため、
# zip 前に必ず world-readable へ正規化する。
chmod -R u+rwX,go+rX policy_server.py requirements.txt model_weights/ vendor/

echo "[zip] 作成中: $OUT"
zip -q -r "$OUT" policy_server.py requirements.txt model_weights/ vendor/ -x "*__pycache__*"
ln -sfn "$OUT" submission-latest.zip

python3 ../PARC2026_pre/validate_submission.py "$OUT" --static

echo "[zip] 完了:"
du -h "$OUT"
ls -la submission-latest.zip
