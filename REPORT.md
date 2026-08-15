# PARC 2026 予選 Track 1 提出モデル レポート

提出ファイル: `submission_20260814_173519.zip`

## 1. モデル情報

| 項目 | 内容 |
|---|---|
| モデル名 / バージョン | SmolVLA-SIDPO v1（自己模倣 + 選好学習による追加学習版） |
| ベースモデル | SmolVLA（`lerobot/smolvla_libero_plus`） |
| ベース重みの入手元 | Hugging Face Hub: `https://huggingface.co/lerobot/smolvla_libero_plus` |
| 使用した重みの revision | `7bb70aa5bc92b82c9239142775d3a173103567ff` |
| 同梱 VLM | `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`（revision `7b375e1b73b1`、トークナイザ／プロセッサ設定のみ同梱。VLM 重みは本体 checkpoint に含む） |
| 提出 zip の SHA256 | `7a9066eccca01a4ba97b8a97cbaff1c0a493f2642b4512f4deac0a3aeec27523` |
| checkpoint (`model_weights/model/model.safetensors`) の SHA256 | `556bcb4ed9b322e54afa2d73adf1314448b97f3e5062f60b1fed790089afe20a` |
| モデル構成 | SmolVLA（VLM 16 層 + action expert、flow matching による行動生成）。総パラメータ約 450M、bf16 保存 |
| 入力 | `agentview_image` / `robot0_eye_in_hand_image`（各 128×128×3、180° 回転して入力）、状態 8 次元 `[eef_pos(3), eef 姿勢の軸角(3), gripper_qpos(2)]`、言語指示 |
| 出力 | 7 次元 `[dx, dy, dz, droll, dpitch, dyaw, gripper]` |
| 推論デバイス | GPU（利用不可時は CPU に自動フォールバック） |

### 推論方式（Action chunk）

- **Action chunk: あり。chunk 長 = 50**（`chunk_size=50`）。
- 提出モデルは chunk を 50 ステップ丸ごと開ループ実行せず、**temporal ensembling** を用いる。
  - **3 ステップごと**に最新観測から新しい 50 ステップ chunk を推論する（`ENSEMBLE_K=3`）。
  - 現在時刻をカバーする全ての有効 chunk の予測を、chunk の経過ステップ数 `a` に対する
    指数重み `w = exp(-m·a)`（`m = 0.05`, `ENSEMBLE_M`）で加重平均し、その 1 ステップ分を出力する。
  - エピソード開始時（`/reset`）に chunk バッファを初期化する。
- 1 回の重い推論は 1 リクエスト内で完結し、GPU 実測で 10 秒制限に対して十分な余裕がある
  （CPU 実行時でも最大約 2.3 秒）。

## 2. 学習情報

### 使用した学習データ（すべて自己収集・自己生成）

外部の人手デモ・公開デモデータセットは学習に使用していない。LIBERO-plus シミュレータ上で
**学習中のポリシー自身をロールアウトさせ、成功エピソードのみを採用**して学習データとした。

- **採否基準は本番採点と同一**: ゴール条件達成 **かつ** 操作対象（BDDL の `:obj_of_interest`）以外の
  全物体の初期位置からの変位（xyz 絶対値和）の最大値が **1 mm 以下**。衝突したエピソードは
  ゴール達成であっても正例から除外する。
- **ドメインランダム化**: LIBERO-plus に登録される摂動バリアントを無作為サンプルして収集した。
  カメラ視点シフト（`view`、観測ノイズを含む）、照明条件（`light`）、背景・テーブルテクスチャ（`table`）、
  妨害物追加（`add`）、物体配置変更（`moved`）、無摂動（`plain`）を含む。収集全体では
  視点摂動が最大の割合を占める。
- **指示文の言い換え**: あらかじめ作成した言い換えテンプレート集（タスク文型ごとに約 10 通り、
  対象物・目的地のスロットを保持）から、エピソード単位で確率 0.6 で言い換えを適用し、
  同一挙動に対する言語表現の頑健性を高めた。
- **選好学習（DPO）用の負例**: 「ゴールは達成したが衝突した」エピソードを別途保存し、負例に用いた。

| 最終段（SI2）の学習データセット | 値 |
|---|---|
| エピソード数 | 1,308 |
| フレーム数 | 187,218 |
| 異なるタスク指示数 | 224 |
| 記録レート | 20 fps |

累積の収集規模は約 2,600 本以上の成功エピソード（各段階で累積プールとして再利用）、
および約 100 本超の「ゴール達成かつ衝突」負例である。

### 学習方法

ベース重みから、**自己模倣（SI: 自己収集した成功エピソードの behavior cloning）**を複数ラウンド行い、
続けて **SI → DPO → SI** の交互ループを実施した。

- **SI（自己模倣）**: 現ポリシーで新規収集 → 過去の収集分と合わせた累積データセットを構築 →
  行動クローニングで追加学習。データセット構築時に上記の言い換えを適用し、学習時に
  画像拡張（ColorJitter 系）を有効化した。
- **DPO（選好学習・衝突への罰則）**: 「クリーン成功」を正例、「ゴール達成だが衝突」を負例として、
  flow matching 損失に対する対照学習を行う。凍結した参照モデル（直前段階の重み）を基準にした
  実装で、ベース挙動からの過度な逸脱を抑制する。

  損失: `softplus( β · [ (L⁺ − L⁺_ref) − (L⁻ − L⁻_ref) ] ) + α · L⁺`

- 各段階の後に、**学習に使用していない held-out タスク群**（固定 seed、視点摂動を含む広域サンプル、
  90 エピソード）で「衝突なし成功率」を測定し、退行した場合は直前のスナップショットへ
  自動ロールバックする運用とした。

### 学習ステップ数・学習対象・ハイパーパラメータ

| 項目 | 値 |
|---|---|
| 学習ステップ数（合計） | 約 28,600 steps（SI 各段 4,000〜5,000 steps × 5 段、DPO 段 600 steps） |
| 学習対象の区分 | **LoRA**（Full fine-tuning ではない） |
| LoRA 設定 | `r = 16`, `lora_alpha = 16` |
| 学習対象パラメータ | action expert のみ（`train_expert_only=true`、vision encoder は凍結 `freeze_vision_encoder=true`）。学習可能パラメータ約 743K / 全体約 450M |
| 学習率 | 1e-4（cosine decay、warmup 100 steps、最終 1e-5） |
| バッチサイズ | 4（DPO 段は正例・負例それぞれ 2） |
| DPO ハイパーパラメータ | β = 0.5、BC アンカー項 α = 1.5 |
| 混合精度 | bf16 |
| 学習後処理 | LoRA をベース重みへマージし、ベースと同じ dtype（bf16 主体）へ復元して保存 |

## 3. 学習・推論時の工夫点

1. **採点基準と一致した学習信号**: 収集フィルタを採点の成功判定（ゴール達成かつ非対象物体の変位
   ≤ 1 mm）と完全に一致させ、「衝突する成功」を学習データから排除した。さらに DPO により
   衝突挙動へ明示的な罰則勾配を与え、「タスクは達成するが物体に触れる」挙動を抑制した。
2. **チャンク境界の不連続への対処**: 50 ステップの chunk を丸ごと開ループ実行すると、chunk 境界で
   行動が不連続になり軌道の滑らかさ（jerk 等）が悪化する。重なり合う複数 chunk の予測を
   指数重みで平均する temporal ensembling により、境界の不連続を構造的に解消しつつ、
   実効的な再計画頻度を高めた。
3. **広いドメインランダム化**: 視点・照明・テクスチャ・妨害物を含む全摂動カテゴリから
   タスクバリアントを無作為抽出して収集し、特定条件への過適合を避けた。
4. **言語指示の頑健化**: 事前作成の言い換え候補集（文型ごとに約 10 通り）を用いて指示文を
   確率的に置換し、表現の揺れに対する頑健性を高めた。
5. **学習に使わない held-out 評価での段階的検証**: 各学習段階を固定 seed の広域 held-out
   スイープで評価し、退行時は自動ロールバックすることで、追加学習による性能劣化を防いだ。
6. **採点環境互換性の確保**: 採点環境（Python 3.10、外部通信遮断、専用 venv、非特権ユーザー実行）で
   確実に起動するよう、Python 3.10 互換に調整した LeRobot 本体を `vendor/` に同梱し、
   トークナイザ／プロセッサ設定をオフラインで解決できるよう同梱、全ファイルを world-readable に
   正規化、マージ後の重みを bf16 に保つ等の対応を行った。提出前に本番同等構成
   （CUDA 13.0.3 / システム Python 3.10 / `--system-site-packages` venv / GPU EGL）の
   コンテナで起動・推論・評価を確認している。

## 4. 権利関係

| 対象 | ライセンス |
|---|---|
| ベースモデル `lerobot/smolvla_libero_plus` | Apache-2.0 |
| VLM `HuggingFaceTB/SmolVLM2-500M-Video-Instruct` | Apache-2.0 |
| 学習データ | **自己生成**（LIBERO-plus シミュレータ上で本モデル自身のロールアウトにより生成）。外部データセットの再配布物は提出物に含まない。生成基盤である LIBERO は MIT License（Copyright (c) 2023 Lifelong Robot Learning）、LIBERO-plus はリポジトリにライセンス表記がなく、LIBERO 由来部分には MIT License が及ぶ |
| 提出物に同梱した第三者コード `lerobot` 0.6.0（`vendor/lerobot`） | Apache-2.0（Python 3.10 互換のための小規模な改変を加えて同梱） |
| その他の依存（`requirements.txt` 記載: torch, torchvision, transformers, accelerate, einops, draccus, safetensors, huggingface-hub, opencv-python-headless, Pillow, gymnasium, num2words 等） | Apache-2.0 / BSD-3-Clause / MIT（各配布元の表記に従う） |
| シミュレータ関連（学習データ生成に使用、提出物には非同梱: MuJoCo, robosuite） | MuJoCo: Apache-2.0、robosuite: MIT License |

## 5. 提出物の構成

`policy_server.py`（推論サーバー: checkpoint ロード + action chunk / temporal ensembling）、
`requirements.txt`（提出物専用 venv 用。`git+`・`--index-url` 等の外部ソース指定は不使用）、
`model_weights/model/`（マージ済み checkpoint、LeRobot 形式・bf16・約 907 MB）、
`model_weights/vlm/`（トークナイザ／プロセッサ設定、約 4.7 MB）、
`vendor/lerobot/`（LeRobot 0.6.0 の Python 3.10 互換調整版）。zip 全体で約 688 MB。
