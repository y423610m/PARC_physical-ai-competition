# PARC 2026 Track 1 — 知見と提出履歴

最終更新: 2026-08-07（replica 提出の評価待ち）

## 提出履歴とスコア

| # | 提出日 | zip | 重み | サービング | サーバースコア |
|---|---|---|---|---|---|
| 1 | 08-03 | 初代 submission.zip | ベース（未学習） | 50-chunk, raw | **0.05**（最高） |
| 2 | 08-04 | `submission_20260804_211348` | RL round-3 | 50-chunk, raw | 0.02 |
| 3 | 08-05 | `submission_20260805_064656` | ベース | 25-chunk + EMA(0.7) | 0.0158（最低） |
| 4 | 08-05 | `submission_20260805_084213`（再ベースライン） | ベース | 50-chunk, raw | 0.02239 |
| 5 | 08-06 | `submission_replica_of_005_20260806_084456` | ベース | 50-chunk, raw | **評価待ち** |

- #1 と #4 は「同じ重み・同じサービング」なのにスコアが 0.05 → 0.022（唯一の差はスキャフォールディング世代）
- #5 は #1 の忠実な複製（下記）。これで「スキャフォールディング犯人説」と「サーバー変動説」を切り分ける

### 提出 #5（replica）が #4 と違う点 = #1 に戻した点

- `requirements.txt` に **torchvision を含む**（#2〜#4 は除外）
- vendor/lerobot は**オリジナルの py3.10 パッチのみ**（torchvision ガード・AutoProcessor フォールバックなし）
- VLM の `preprocessor_config.json` が**未改変**（`SmolVLMImageProcessor`。#2〜#4 は `SmolVLMImageProcessorPil`）
- `MyPolicy` に平滑化コードなし
- 唯一の意図的差分: ファイル権限 0644 保証（#1 は HF キャッシュ由来で偶然 0644 だった）

### 結果の読み方（提出 #5 のスコア）

- **≈0.05** → スキャフォールディング退行が確定。次は 1 変更ずつ二分探索
  （第一容疑者: torchvision の有無による依存解決の変化、次点: PIL プロセッサ設定）
- **≈0.022** → スキャフォールディングは無実。#1 と #4 の差はサーバー側の変動
  （日によるタスクセット/依存バージョンの違い、または評価ノイズ）。
  → 単発の提出スコア差は信用できず、以後は反復提出で平均を取る運用へ

## 最重要の教訓

### 1. ローカル評価は本番と 2 回逆相関した

| 施策 | ローカル (4 example タスク, n=10) | サーバー |
|---|---|---|
| RL 学習（rejection sampling 3+3 ラウンド） | 2.5% → 12.5% | 0.05 → 0.02 |
| 25-step 再計画 + EMA 平滑化 | 5% → **75%**、jerk -19%、path -53% | 0.05 → 0.0158 |

**ローカルの 4 example タスクを最適化ターゲットにしてはいけない。**
本番タスクセットは非公開で、ローカルに bddl が無い摂動カテゴリ（カメラ視点シフト、
ノイズ等）を含む。Docker 検証もタスクが同じなので同様に信用できない。

### 2. サービング変更の仮説（0.0158 の敗因候補）

- 25-step 再計画は重い推論が 2 倍 → 本番ハードでエピソード時間予算を圧迫した可能性
- OOD タスクでは頻繁な再計画が知覚ノイズを 2 倍取り込む（in-distribution では逆に有利）

### 3. 本番環境の罠（すべて実地で発見・修正済み）

1. **採点サーバーは Python 3.10** で requirements をインストールするが、lerobot==0.6.0 は
   requires-python>=3.12 → vendor/ に py3.10 互換パッチ版を同梱
2. **オフライン環境**: 保存済み tokenizer_processor が HF Hub を見に行く →
   `tokenizer_name` を同梱 VLM assets に上書き
3. **torchvision 事故**: 共有 venv 型の採点では CPU torch + CUDA torchvision で
   `torchvision::nms does not exist` → サーバー起動失敗（キットの Docker で発見）。
   ※ただし #1 は torchvision 入りで 0.05 を取っており、本番の fresh-venv では
   正しく解決される可能性が高い（replica で検証中）
4. **ファイル権限**: `save_pretrained` は 0600 で保存する。本番サンドボックスは
   root で unzip → 非特権ユーザーでサーバー起動のため 0600 のモデルが読めず 0 点。
   **ローカル Docker では再現しない**（sandbox モジュール非公開・root 実行のため）。
   → `train.py` と `zip.sh` が 0644 を強制
5. **LoRA マージは dtype を fp32 に昇格**させる（906MB→1.2GB、CPU 推論 ~40% 減速、
   /act 10 秒制限のマージンを侵食）→ merge 後にベースの dtype へ復元
6. スコアは**軌道品質（jerk / SPARC / path length）を含む**（ユーザー確認済み）

### 4. 技術メモ

- SmolVLA I/O 規約: 画像 180° 回転（`[::-1,::-1]`）、state=[eef_pos(3), 軸角(3),
  gripper(2)]（8 次元）、入力キーは rename マップの「元」名、task は list[str]
- action chunking: chunk_size=50。`/act` 50 回に 1 回だけ重い推論（CPU で ~1-2 秒）
- LIBERO-plus はスイートあたり ~2500 摂動バリアントを登録するが、一部カテゴリは
  bddl/init ファイル非同梱（= ローカルで練習不可能な本番出題範囲が存在する）
- RL ループの副産物: 累積 511 成功エピソード（`rollouts/`）、モデルスナップショット
  （`outputs/rl_runs/*/`, `outputs/rl_round3_model_20260804`）は保存済み

## インフラ（再利用可能な資産）

- pixi タスク: `train`（--resume/--dataset-root）/ `eval` / `viz` / `collect` /
  `build-dataset` / `rl-loop`（退行時ロールバック付き自動ループ）/ `tb` / `zip`
  （タイムスタンプ付き・権限正規化）/ `docker-eval`
- 環境: eval venv（py3.10, CPU）と train0 venv（py3.12, GPU）は分離。
  システムライブラリは pixi global（imagemagick / mesalib / ffmpeg）
- git: ワークスペースは `/home/pixy/parc`（生成物は ignore）、キット改変は
  `PARC2026_pre` の `local-changes` ブランチ

## 未解決の問い

1. #1 (0.05) vs #4 (0.022) の差の原因 — replica（#5）の結果で判明する
2. サーバースコアの構成（成功率と軌道メトリクスの重み）— 不明
3. サーバー評価の分散 — 同一 zip の反復提出でしか測れない
4. 提出回数制限 — 実験計画の律速。**要確認**
