# train1 — notebook レシピ実験ワークスペース

`PARC2026_pre/examples/smolvla_libero_spatial_lora.ipynb`（主催者の公式例）と
同一条件の学習を行うための train0 のコピー。train0 は安定版（提出 0.14783 の
再現ライン）として凍結し、実験はこちらで行う。

```bash
pixi run train1        # notebook レシピで学習（引数なし = 完全一致）
pixi run eval1         # Track1 評価
pixi run zip1          # 提出 zip 作成（動的検証ゲート付き）
PORT=8001 bash eval.sh # train0 のサーバーと同時に動かす場合
```
