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
    p.add_argument("--lr", type=float, default=1e-4,
                   help="学習率（fine-tune はベースからの逸脱が本番劣化を招くため控えめが既定）")
    p.add_argument("--rephrase-p", type=float, default=0.5,
                   help="データセット化時に指示文を言い換える確率")
    p.add_argument("--gate-seed", type=int, default=999,
                   help="held-out 検証 sweep の固定 seed（収集 seed と重ならないこと）")
    p.add_argument("--gate-tasks", type=int, default=15,
                   help="検証 sweep のスイートごとのタスク数（view 込みの広域分布）")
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


def gate_sweep(args, out: Path) -> dict:
    """held-out 検証: 固定 seed の view 込み広域サンプルで clean success を測る。

    4 example タスク評価は本番と 2 回逆相関した実績があるため、gating は
    摂動全 family を含むこの sweep を正とする（学習には使わない）。
    """
    run(["bash", "collect.sh",
         "--max-tasks", args.gate_tasks,
         "--episodes-per-task", 2,
         "--max-steps", args.max_steps,
         "--seed", args.gate_seed,
         "--out", out], "gate-sweep")
    s = json.loads((out / "summary.json").read_text())
    total = s["kept"] + s["goal_but_collision"] + s["no_goal"]
    s["clean_success_rate"] = s["kept"] / total if total else 0.0
    return s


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

    from torch.utils.tensorboard import SummaryWriter

    tb = SummaryWriter(log_dir=str(HERE / "outputs" / "tb" / f"rl_{run_dir.name}"))
    log(f"開始: {run_dir}（{args.rounds} ラウンド）TensorBoard: rl_{run_dir.name}")
    log("ラウンド 0: 現在のモデルの基準評価（held-out 広域 sweep）")
    gate0 = gate_sweep(args, run_dir / "gate_round0")
    score = gate0["clean_success_rate"]
    tb.add_scalar("gate/clean_success", score, 0)
    summary["rounds"].append({"round": 0, "gate": gate0})
    save_summary()
    log(f"基準 clean success: {score:.1%}")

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
        total = kept + collect_summary["goal_but_collision"] + collect_summary["no_goal"]
        tb.add_scalar("collect/kept", kept, i)
        tb.add_scalar("collect/kept_rate", kept / total if total else 0.0, i)
        for fam, k in collect_summary.get("kept_by_family", {}).items():
            tb.add_scalar(f"collect/kept_{fam.replace('/', '_')}", k, i)
        log(f"収集: {kept} エピソード採用（{kept / total if total else 0:.1%}）")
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
             "--rollouts", *rollout_dirs, "--out", dataset_dir,
             "--rephrase-p", args.rephrase_p],
            "build-dataset",
        )

        # 3) 継続学習（クラッシュ時は merge 前に落ちるためモデルは無傷）
        run(
            [sys.executable, "train.py", "--resume",
             "--dataset-root", dataset_dir,
             "--steps", args.steps, "--batch-size", args.batch_size,
             "--lr", args.lr],
            "train",
        )

        # 4) held-out 広域 sweep で gating
        gate = gate_sweep(args, run_dir / f"gate_round{i}")
        new_score = gate["clean_success_rate"]
        entry["gate"] = gate
        tb.add_scalar("gate/clean_success", new_score, i)
        tb.flush()
        log(f"ラウンド {i} clean success: {new_score:.1%}（前: {score:.1%}）")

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
