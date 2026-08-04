# train0 — SmolVLA 学習ワークスペース

提出テンプレート（`PARC2026_pre/submission_template/`）をベースに、`MyPolicy` を
SmolVLA（LeRobot v0.6.0）実装に置き換えたもの。venv は uv 管理（`pyproject.toml`）。

## 使い方（pixi タスク、ワークスペースルートから）

```bash
pixi run train                                   # LoRA 学習 → マージ
pixi run train -- --resume                       # model_weights/model から継続学習
pixi run train -- --steps 20000 --batch-size 4   # 引数は train.py へ渡る
pixi run eval                                    # サーバー起動 + Track1 評価（自動停止）
pixi run eval -- --n-episodes 5 --tasks <task_id>
pixi run viz                                     # ロールアウト動画 + 軌道プロット → viz/
pixi run viz -- --list-tasks                     # タスク一覧
pixi run viz -- --task <task_id> --episodes 3 --camera 256
MODEL_DIR=$PWD/outputs/base_model pixi run viz   # 別の重みで可視化（eval も同様）
pixi run zip                                     # 提出 zip 作成（タイムスタンプ付き）+ 静的チェック
pixi run docker-eval                             # 最新 zip を本番同等 Docker でエンドツーエンド検証
```

## RL（rejection sampling）ループ

模倣学習の demo には「衝突しない」という本番の成功条件が入っていないため、
シミュレータで現在のポリシーを走らせ、**ゴール達成かつ無衝突**のエピソードだけを
集めて追加学習する自己改善ループを回す:

```bash
pixi run rl-loop                     # (collect → build-dataset → train → eval) × 3 ラウンド
pixi run rl-loop -- --rounds 5 --steps 8000 --max-tasks 100
```

- 各ラウンド前にモデルをスナップショットし、評価成功率が
  `--regress-tolerance`（既定 10pp）を超えて下がったら復元して停止する
- 学習データは累積（round1 + round2 + …）。`--extra-rollouts` で既存データも含められる
- 成果物とサマリ: `outputs/rl_runs/<日時>/summary.json`
- 1 ラウンド ≈ 1.5 時間（収集が支配的）

各工程は個別にも実行できる:

```bash
pixi run collect -- --episodes-per-task 20          # 1) 成功エピソード収集 → rollouts/<日時>
pixi run build-dataset -- --rollouts rollouts/<日時>  # 2) LeRobot データセット化 → datasets/<name>
pixi run train -- --resume --dataset-root datasets/<name> --steps 5000   # 3) 継続学習
pixi run eval -- --n-episodes 10                     # 4) 検証
```

- 収集は本番と同一の判定（`:obj_of_interest` 以外の変位 ≤ 1mm）でフィルタする
- 画像は HuggingFaceVLA 規約（180°回転）でデータセットに保存する（MyPolicy の前処理と整合）
- flow matching のサンプリング揺らぎが探索になる。成功率が低いタスクは
  `--keep-failures` で失敗も保存して分析する

## 使い方（手動）

```bash
uv sync                                # venv 作成（初回）

uv run fetch_base_model.py             # ベースモデル + VLM assets を model_weights/ へ
uv run policy_server.py --port 8000    # ポリシーサーバー起動（未学習ベースでも動く）

# 評価（別ターミナル、PARC2026_pre で source env.sh 済み）
python -m pipeline --server-url http://localhost:8000 --track track1 --n-episodes 2

# 可視化（評価 venv で実行、サーバーに HTTP 接続する）
python ../train0/visualize.py --list-tasks
python ../train0/visualize.py --task <task_id> --episodes 1

# 学習（LoRA → マージ済みモデルを model_weights/model に保存）
uv run train.py --steps 3000 --batch-size 1

# 提出物の作成と検証
zip -r submission.zip policy_server.py requirements.txt model_weights/
python ../PARC2026_pre/validate_submission.py submission.zip
```

## 構成

| ファイル | 役割 |
|---|---|
| `policy_server.py` | 提出物本体。`MyPolicy` が `model_weights/model` の SmolVLA を推論 |
| `requirements.txt` | 提出物の依存（`lerobot[smolvla]==0.6.0`、PyPI のみ） |
| `fetch_base_model.py` | `lerobot/smolvla_libero_plus` を `model_weights/` に配置 |
| `train.py` | LoRA 追加学習 → マージ（notebook の script 版） |
| `visualize.py` | ロールアウト動画 + 軌道プロット（評価 venv で実行） |
| `model_weights/model/` | 提出するモデル（学習前 = ベースのコピー、学習後 = マージ済み） |
| `model_weights/vlm/` | VLM トークナイザ/プロセッサ（採点環境は外部通信不可のため同梱) |
| `vendor/lerobot/` | lerobot 0.6.0 本体（Python 3.10 互換パッチ済み）。採点環境の pip は Python 3.10 のため `lerobot==0.6.0`（requires-python>=3.12）を直接インストールできない |

## 注意

- 採点環境相当（Python 3.10 + オフライン）での動作確認は
  `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` を付けた 3.10 venv でテスト済み。
- 提出 zip は `policy_server.py requirements.txt model_weights/ vendor/` を含める
  （`.venv` と `__pycache__` は除外する）。
