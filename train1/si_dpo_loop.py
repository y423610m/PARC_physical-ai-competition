#!/usr/bin/env python
"""SI（自己模倣）→ DPO（衝突罰則）→ SI → … の交互ループ（締切対応・自動 gate/rollback）。

    uv run si_dpo_loop.py --deadline "2026-08-14 17:00"

各ステージ後に held-out gate（seed 999, view 込み 90 ep）で clean success を測り、
ベストから 8pp 超の退行はスナップショットへ自動復元。締切から逆算して
残ステージをスキップする。TB: outputs/tb/sidpo_<ts>/
"""

import argparse
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = HERE / "model_weights" / "model"

FFMPEG_LIB = str(Path.home() / ".pixi" / "envs" / "ffmpeg" / "lib")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deadline", required=True, help='"YYYY-MM-DD HH:MM"（学習完了の期限）')
    p.add_argument("--init-weights", type=Path,
                   default=HERE / "outputs" / "rl_runs" / "20260813_013616" / "round2_model_before",
                   help="開始重み（既定: RL v3-R1 = ローカル最高 55.6%）")
    p.add_argument("--seed0", type=int, default=80)
    p.add_argument("--extra-pools", type=Path, nargs="*", default=[],
                   help="累積データに常に含める既存ロールアウトディレクトリ")
    return p.parse_args()


def log(msg):
    print(f"[sidpo] {time.strftime('%H:%M:%S')} {msg}", flush=True)


def sh(cmd, **env):
    e = dict(os.environ, LD_LIBRARY_PATH=FFMPEG_LIB, **{k: str(v) for k, v in env.items()})
    log("run: " + " ".join(map(str, cmd)))
    subprocess.run([str(c) for c in cmd], check=True, cwd=HERE, env=e)


def snapshot(dst):
    shutil.rmtree(dst, ignore_errors=True)
    subprocess.run(["cp", "-al", str(MODEL), str(dst)], check=True)


def restore(src):
    shutil.rmtree(MODEL)
    subprocess.run(["cp", "-al", str(src), str(MODEL)], check=True)


def gate(out: Path) -> float:
    sh(["bash", "collect.sh", "--max-tasks", 15, "--episodes-per-task", 2,
        "--max-steps", 300, "--seed", 999, "--out", out], PORT=8010)
    s = json.loads((out / "summary.json").read_text())
    total = s["kept"] + s["goal_but_collision"] + s["no_goal"]
    return s["kept"] / total if total else 0.0


def hours_left(deadline: datetime) -> float:
    return (deadline - datetime.now()).total_seconds() / 3600


def main():
    args = parse_args()
    deadline = datetime.strptime(args.deadline, "%Y-%m-%d %H:%M")
    run = HERE / "outputs" / "sidpo" / time.strftime("%Y%m%d_%H%M%S")
    run.mkdir(parents=True)
    roll = HERE / "rollouts" / f"sidpo_{run.name}"

    from torch.utils.tensorboard import SummaryWriter
    tb = SummaryWriter(log_dir=str(HERE / "outputs" / "tb" / f"sidpo_{run.name}"))

    # 累積データプール（正例は build_dataset の ep*_ok 選別、負例はフラグで選別）
    pools = [HERE / "rollouts" / "dpo_round1", HERE / "rollouts" / "dpo_v3_data"] + list(args.extra_pools)

    restore_src = args.init_weights
    log(f"開始重み: {restore_src}")
    restore(restore_src)

    best = gate(run / "gate0")
    tb.add_scalar("gate/clean_success", best, 0)
    log(f"gate0 = {best:.1%}")
    summary = {"stages": [{"stage": "init", "gate": best}]}

    def save():
        (run / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    save()
    stage_idx = 0
    si_round = 0

    def do_si(collect_new: bool):
        nonlocal best, stage_idx, si_round
        stage_idx += 1
        si_round += 1
        snap = run / f"snap{stage_idx}"
        snapshot(snap)
        if collect_new:
            out = roll / f"si{si_round}"
            sh(["bash", "collect.sh", "--max-tasks", 60, "--episodes-per-task", 3,
                "--max-steps", 300, "--seed", args.seed0 + si_round,
                "--keep-failures", "--out", out], PORT=8010)
            pools.append(out)
        ds = HERE / "datasets" / f"sidpo_{run.name}_si{si_round}"
        sh(["uv", "run", "build_dataset.py", "--rollouts", *pools, "--out", ds,
            "--rephrase-p", 0.6])
        sh(["uv", "run", "train.py", "--init-weights", MODEL, "--dataset-root", ds,
            "--steps", 4000, "--batch-size", 4, "--lr", 1e-4, "--image-transforms"])
        g = gate(run / f"gate{stage_idx}_si{si_round}")
        tb.add_scalar("gate/clean_success", g, stage_idx)
        summary["stages"].append({"stage": f"SI{si_round}", "gate": g, "dataset": str(ds)})
        if g < best - 0.08:
            log(f"SI{si_round} 退行 {g:.1%} < {best:.1%}-8pp → rollback")
            restore(snap)
            summary["stages"][-1]["rolled_back"] = True
        else:
            best = max(best, g)
        save()
        return ds

    def do_dpo(pos_ds: Path):
        nonlocal best, stage_idx
        stage_idx += 1
        snap = run / f"snap{stage_idx}"
        snapshot(snap)
        neg_out = HERE / "datasets" / f"sidpo_{run.name}_neg{stage_idx}"
        sh(["uv", "run", "build_dpo_dataset.py", "--rollouts", *pools,
            "--out", neg_out, "--neg-only"])
        ref = run / f"ref{stage_idx}"
        snapshot(ref)  # 参照 = 現在の重み（ローカルドリフトを束縛）
        sh(["uv", "run", "train_dpo.py", "--pos", pos_ds,
            "--neg", Path(str(neg_out) + "_neg"),
            "--init-dir", snap, "--ref-dir", ref,
            "--steps", 600, "--beta", 0.5, "--alpha", 1.5])
        g = gate(run / f"gate{stage_idx}_dpo")
        tb.add_scalar("gate/clean_success", g, stage_idx)
        summary["stages"].append({"stage": f"DPO{stage_idx}", "gate": g})
        if g < best - 0.08:
            log(f"DPO 退行 {g:.1%} → rollback")
            restore(snap)
            summary["stages"][-1]["rolled_back"] = True
        else:
            best = max(best, g)
        save()

    # ---- ループ（締切から逆算してスキップ）----
    ds = do_si(collect_new=True)                    # SI1（~2.3h）
    if hours_left(deadline) > 1.0:
        do_dpo(ds)                                  # DPO1（~0.6h）
    if hours_left(deadline) > 2.6:
        ds = do_si(collect_new=True)                # SI2（~2.4h）
    if hours_left(deadline) > 1.0:
        do_dpo(ds)                                  # DPO2（~0.6h）
    if hours_left(deadline) > 0.7:
        # 仕上げの SI-lite（新規収集なし・再アンカー）
        ds = do_si(collect_new=False)

    tb.close()
    log(f"ループ完了。best gate = {best:.1%}  summary: {run/'summary.json'}")


if __name__ == "__main__":
    main()
