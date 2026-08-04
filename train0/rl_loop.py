#!/usr/bin/env python
"""RL（rejection sampling）自己改善ループの自動化。

1 コマンドで collect → build-dataset → train → eval を複数ラウンド回す。
各ラウンド前にモデルをスナップショットし、評価が退行したら復元して停止する
（eval gating）。個々の工程は既存スクリプトをそのまま使う。

    pixi run rl-loop                              # 既定: 3 ラウンド
    pixi run rl-loop -- --rounds 5 --steps 8000
    pixi run rl-loop -- --extra-rollouts rollouts/round1   # 既存データも学習に含める

成果物: outputs/rl_runs/<日時>/
    round<i>_model_before/   ラウンド開始時のモデル（ロールバック用スナップショット）
    round<i>_eval.json       ラウンド終了時の評価結果
    summary.json             ラウンドごとの kept 数・成功率の推移
"""

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL_DIR = HERE / "model_weights" / "model"
RESULTS_JSON = HERE.parent / "PARC2026_pre" / "results" / "server_8000.json"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--max-tasks", type=int, default=80, help="収集: スイートごとのタスク数")
    p.add_argument("--episodes-per-task", type=int, default=4, help="収集: タスクごとのエピソード数")
    p.add_argument("--max-steps", type=int, default=300, help="収集: エピソードの最大ステップ数")
    p.add_argument("--steps", type=int, default=5000, help="学習ステップ数/ラウンド")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--seed", type=int, default=42, help="ラウンド i の収集 seed = seed + i")
    p.add_argument(
        "--regress-tolerance", type=float, default=0.10,
        help="成功率がこの幅を超えて下がったらロールバックして停止（n=10 の揺らぎ ±10pp を考慮）",
    )
    p.add_argument(
        "--extra-rollouts", type=Path, nargs="*", default=[],
        help="学習データに常に含める既存ロールアウトディレクトリ",
    )
    return p.parse_args()


def log(msg: str) -> None:
    print(f"[rl-loop] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def run(cmd: list, phase: str) -> None:
    log(f"{phase}: {' '.join(map(str, cmd))}")
    subprocess.run([str(c) for c in cmd], check=True, cwd=HERE)


def snapshot_model(dst: Path) -> None:
    """model_weights/model をハードリンクでスナップショットする（同一 FS ならほぼ無コスト）。"""
    shutil.rmtree(dst, ignore_errors=True)
    subprocess.run(["cp", "-al", str(MODEL_DIR), str(dst)], check=True)


def restore_model(src: Path) -> None:
    shutil.rmtree(MODEL_DIR)
    subprocess.run(["cp", "-al", str(src), str(MODEL_DIR)], check=True)


def evaluate(n_episodes: int, save_as: Path) -> float:
    """eval.sh で Track1 を評価し、結果 JSON を保存して平均成功率を返す。"""
    run(["bash", "eval.sh", "--n-episodes", n_episodes, "--max-steps", 600], "eval")
    shutil.copy2(RESULTS_JSON, save_as)
    result = json.loads(save_as.read_text())
    track = result["tracks"][0]
    if track["overall_metrics"].get("error"):
        raise RuntimeError(f"評価が error 扱いになりました: {save_as}")
    return float(track["overall_metrics"]["mean_success_rate"])


def main() -> None:
    args = parse_args()

    run_dir = HERE / "outputs" / "rl_runs" / time.strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True)
    rollout_root = HERE / "rollouts" / run_dir.name
    summary: dict = {"config": vars(args) | {"extra_rollouts": [str(p) for p in args.extra_rollouts]},
                     "rounds": []}

    def save_summary() -> None:
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False, default=str)
        )

    log(f"開始: {run_dir}（{args.rounds} ラウンド）")
    log("ラウンド 0: 現在のモデルの基準評価")
    score = evaluate(args.eval_episodes, run_dir / "round0_eval.json")
    summary["rounds"].append({"round": 0, "mean_success_rate": score})
    save_summary()
    log(f"基準成功率: {score:.1%}")

    rollout_dirs = [p for p in args.extra_rollouts]

    for i in range(1, args.rounds + 1):
        log(f"===== ラウンド {i}/{args.rounds} =====")
        entry: dict = {"round": i}

        before = run_dir / f"round{i}_model_before"
        snapshot_model(before)

        # 1) 収集（現在のモデルで。seed をずらして毎回別のタスクバリアントを引く）
        round_rollouts = rollout_root / f"round{i}"
        run(
            ["bash", "collect.sh",
             "--max-tasks", args.max_tasks,
             "--episodes-per-task", args.episodes_per_task,
             "--max-steps", args.max_steps,
             "--seed", args.seed + i,
             "--out", round_rollouts],
            "collect",
        )
        collect_summary = json.loads((round_rollouts / "summary.json").read_text())
        entry["collect"] = collect_summary
        kept = collect_summary["kept"]
        log(f"収集: {kept} エピソード採用")
        if kept == 0:
            entry["stopped"] = "no_episodes_kept"
            summary["rounds"].append(entry)
            save_summary()
            log("採用エピソード 0 のため停止")
            return
        rollout_dirs.append(round_rollouts)

        # 2) データセット化（累積: これまでの全ラウンド + extra）
        dataset_dir = HERE / "datasets" / f"{run_dir.name}_r{i}"
        run(
            [sys.executable, "build_dataset.py",
             "--rollouts", *rollout_dirs, "--out", dataset_dir],
            "build-dataset",
        )

        # 3) 継続学習（クラッシュ時は merge 前に落ちるためモデルは無傷）
        run(
            [sys.executable, "train.py", "--resume",
             "--dataset-root", dataset_dir,
             "--steps", args.steps, "--batch-size", args.batch_size],
            "train",
        )

        # 4) 評価 + gating
        new_score = evaluate(args.eval_episodes, run_dir / f"round{i}_eval.json")
        entry["mean_success_rate"] = new_score
        log(f"ラウンド {i} 成功率: {new_score:.1%}（前: {score:.1%}）")

        if new_score < score - args.regress_tolerance:
            log(f"退行（{score:.1%} → {new_score:.1%} > 許容 {args.regress_tolerance:.0%}）。"
                f"モデルを {before} から復元して停止")
            restore_model(before)
            entry["rolled_back"] = True
            summary["rounds"].append(entry)
            save_summary()
            return

        score = max(score, new_score)
        summary["rounds"].append(entry)
        save_summary()

    log(f"完了: {args.rounds} ラウンド、最終成功率 {score:.1%}")
    log(f"サマリ: {run_dir / 'summary.json'}")
    log("提出物を更新する場合: pixi run zip")


if __name__ == "__main__":
    main()
