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

# ---- 検証ゲート（スキップ不可）----
# 1) 静的チェック
python3 ../PARC2026_pre/validate_submission.py "$OUT" --static

# 2) 動的チェック: 採点環境相当（Python 3.10 + 提出 requirements + オフライン）で
#    zip からサーバーを起動し /health→/reset→/act とレイテンシを検査する。
#    失敗した zip は生成物として残さない（過去に未検証 zip の提出で 0 点を繰り返したため）。
VENV=.venv-submission
if [ ! -x "$VENV/bin/python" ]; then
    echo "[zip] 検証用 venv (py3.10 + requirements) を作成"
    uv venv "$VENV" --python 3.10
    uv pip install --python "$VENV/bin/python" -r requirements.txt \
        --index-url https://download.pytorch.org/whl/cpu \
        --extra-index-url https://pypi.org/simple --index-strategy unsafe-best-match -q
fi
echo "[zip] 動的検証（オフライン py3.10 でサーバー起動 → I/O スモーク）"
if ! HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$VENV/bin/python" ../PARC2026_pre/validate_submission.py "$OUT"; then
    rm -f "$OUT"
    echo "[zip] 動的検証 FAIL → zip を削除しました。提出しないでください。"
    exit 1
fi

ln -sfn "$OUT" submission-latest.zip
echo "[zip] 完了（静的+動的 PASS）:"
du -h "$OUT"
ls -la submission-latest.zip
