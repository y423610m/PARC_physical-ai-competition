#!/usr/bin/env python
"""RL (rejection sampling) 用のロールアウト収集。

現在のポリシーをシミュレータで走らせ、**本番の成功判定と同じ基準**
（ゴール達成 かつ 対象外物体の変位 ≤ 1mm）を満たしたエピソードだけを保存する。
保存されたエピソードは build_dataset.py で LeRobot データセットに変換し、
継続学習（train.py --resume --dataset-root ...）に使う。

visualize.py と同じく **評価 venv**（PARC2026_pre の env.sh）で動かし、
ポリシーには HTTP で接続する:

    # ターミナル 1（train0 venv）
    uv run policy_server.py --port 8000

    # ターミナル 2（評価 venv）
    python ../train0/collect.py --suites libero_spatial --episodes-per-task 10

または pixi タスクで一括実行: pixi run collect -- --episodes-per-task 10
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARC_ROOT = HERE.parent / "PARC2026_pre"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-url", default="http://localhost:8000")
    p.add_argument(
        "--suites", nargs="+",
        default=["libero_spatial", "libero_object", "libero_goal"],
        help="収集対象のベンチマークスイート（libero_t1 も指定可）",
    )
    p.add_argument("--tasks", nargs="+", default=None, help="タスク名で絞り込み（省略時は全タスク）")
    def _regex(v: str):
        try:
            return re.compile(v)
        except re.error as e:
            raise argparse.ArgumentTypeError(f"不正な正規表現: {v!r} ({e})")

    p.add_argument(
        "--name-filter", type=_regex, default=None,
        help="タスク名の正規表現フィルタ（例: '_view_' で視点摂動バリアントのみ収集）",
    )
    p.add_argument(
        "--max-tasks", type=int, default=30,
        help="スイートごとにランダムサンプルするタスク数（LIBERO-plus の各スイートは"
             "摂動バリアントを含めて約 2500 タスクあるため全件は非現実的）。0 で全タスク",
    )
    p.add_argument("--episodes-per-task", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=400)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--out", type=Path, default=None,
        help="保存先（既定: rollouts/<日時>）",
    )
    p.add_argument(
        "--keep-failures", action="store_true",
        help="失敗エピソードも保存する（分析用。学習には使わない）",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    for path in (str(PARC_ROOT), str(PARC_ROOT / "LIBERO-plus"), str(PARC_ROOT / "compe")):
        if path not in sys.path:
            sys.path.insert(0, path)

    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    from pipeline.remote_policy import RemotePolicyClient

    out_dir = args.out or (HERE / "rollouts" / time.strftime("%Y%m%d_%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)

    config = EvalConfig(seed=args.seed, max_steps_per_episode=args.max_steps)
    manager = EnvironmentManager(config)
    policy = RemotePolicyClient(server_url=args.server_url)
    policy.wait_for_server()

    stats = {"kept": 0, "goal_but_collision": 0, "no_goal": 0, "error": 0}
    kept_by_family: dict[str, int] = {}
    attempts_by_family: dict[str, int] = {}
    t_start = time.time()

    from pipeline.environment import TaskInfo
    from libero_naming import (
        base_bddl,
        family_of,
        instruction_for,
        is_redundant_view_variant,
    )

    rng = np.random.default_rng(args.seed)

    def sample_tasks(suite_name: str) -> list:
        """スイートからタスクをランダムサンプルする（遅延ロード）。

        LIBERO-plus は約 2500 バリアント/スイートを登録するが、一部の摂動タイプは
        bddl / init ファイルが同梱されていない。存在するものだけを採用する。
        全タスクの init states を先読みする manager.get_task_infos() は使わない。
        """
        suite_obj = manager.get_task_suite(suite_name)
        n = suite_obj.get_num_tasks()
        order = rng.permutation(n) if args.max_tasks else range(n)
        picked = []
        skipped = 0
        for i in order:
            task = suite_obj.get_task(int(i))
            if args.tasks and task.name not in args.tasks:
                continue
            if args.name_filter and not args.name_filter.search(task.name):
                continue
            if is_redundant_view_variant(task.name):
                # 恒等視点 + initstate 摂動はハーネスの init 復元で消えるためベースの重複
                skipped += 1
                continue
            bddl = suite_obj.get_task_bddl_file_path(int(i))
            if not Path(base_bddl(bddl)).is_file():
                skipped += 1
                continue
            try:
                init_states = suite_obj.get_task_init_states(int(i))
            except Exception:  # 一部スイート/バリアントは FileNotFoundError 以外でも落ちる
                skipped += 1
                continue
            picked.append(TaskInfo(
                task_id=int(i), name=task.name, language=task.language,
                bddl_file=bddl, init_states=init_states, benchmark_name=suite_name,
            ))
            if args.max_tasks and len(picked) >= args.max_tasks:
                break
        print(
            f"[collect] {suite_name}: {len(picked)} タスク採用"
            f"（ファイル欠損でスキップ {skipped}）",
            flush=True,
        )
        return picked

    for suite in args.suites:
        task_infos = sample_tasks(suite)

        for task in task_infos:
            env = None
            task_dir = out_dir / suite / task.name
            kept_task = 0

            try:
                env = manager.create_env(task)
                obj_of_interest = parse_obj_of_interest(base_bddl(task.bddl_file))
                instruction = instruction_for(task.bddl_file) or task.language
                init_states = np.asarray(task.init_states)
                for ep in range(args.episodes_per_task):
                    env.reset()
                    env.sim.set_state_from_flattened(init_states[ep % len(init_states)])
                    env.sim.forward()
                    dummy = np.zeros(env.robots[0].action_dim)
                    for _ in range(10):
                        obs, _, _, _ = env.step(dummy)

                    object_init_pos = {
                        k[:-4]: np.asarray(obs[k]).copy()
                        for k in obs
                        if k.endswith("_pos")
                        and not k.startswith("robot0")
                        and not k.endswith("_to_robot0_eef_pos")
                        and k[:-4] not in obj_of_interest
                    }
                    max_disp: dict[str, float] = {}

                    policy.reset(instruction=instruction, seed=args.seed + ep)

                    front, wrist = [], []
                    eef_pos, eef_quat, grip = [], [], []
                    actions = []
                    done = False

                    for _ in range(args.max_steps):
                        front.append(obs["agentview_image"].copy())
                        wrist.append(obs["robot0_eye_in_hand_image"].copy())
                        eef_pos.append(obs["robot0_eef_pos"].copy())
                        eef_quat.append(obs["robot0_eef_quat"].copy())
                        grip.append(obs["robot0_gripper_qpos"].copy())

                        action = policy.get_action(obs)
                        actions.append(action.copy())
                        obs, _, done, _ = env.step(action)

                        for name, p0 in object_init_pos.items():
                            cur = obs.get(name + "_pos")
                            if cur is not None:
                                d = float(np.sum(np.abs(np.asarray(cur) - p0)))
                                max_disp[name] = max(max_disp.get(name, 0.0), d)
                        if done:
                            break

                    collided = any(d > 0.001 for d in max_disp.values())
                    success = bool(done) and not collided
                    fam = family_of(task.name)
                    attempts_by_family[fam] = attempts_by_family.get(fam, 0) + 1
                    if success:
                        kept_by_family[fam] = kept_by_family.get(fam, 0) + 1

                    if success:
                        stats["kept"] += 1
                        kept_task += 1
                    elif done:
                        stats["goal_but_collision"] += 1
                    else:
                        stats["no_goal"] += 1

                    if success or args.keep_failures:
                        task_dir.mkdir(parents=True, exist_ok=True)
                        tag = "ok" if success else "fail"
                        np.savez_compressed(
                            task_dir / f"ep{ep:03d}_{tag}.npz",
                            front=np.asarray(front, dtype=np.uint8),
                            wrist=np.asarray(wrist, dtype=np.uint8),
                            eef_pos=np.asarray(eef_pos, dtype=np.float32),
                            eef_quat=np.asarray(eef_quat, dtype=np.float32),
                            gripper_qpos=np.asarray(grip, dtype=np.float32),
                            actions=np.asarray(actions, dtype=np.float32),
                            instruction=instruction,
                            goal=bool(done),
                            collided=bool(collided),
                            task_name=task.name,
                            suite=suite,
                            success=success,
                        )

                    print(
                        f"[collect] {task.name} ep{ep}: "
                        f"{'採用' if success else 'goal未達' if not done else '衝突で棄却'} "
                        f"(steps={len(actions)})",
                        flush=True,
                    )
            except Exception as exc:  # 1 タスクの失敗で全体を止めない
                stats["error"] += 1
                print(f"[collect] {task.name} でエラー: {exc}", flush=True)
            finally:
                if env is not None:
                    env.close()

            print(
                f"[collect] === {task.name}: {kept_task}/{args.episodes_per_task} 採用 "
                f"(累計 kept={stats['kept']}, 経過 {time.time() - t_start:.0f}s) ===",
                flush=True,
            )

    summary = {**stats, "kept_by_family": kept_by_family,
               "attempts_by_family": attempts_by_family,
               "elapsed_sec": time.time() - t_start, "out": str(out_dir)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[collect] 完了: {json.dumps(summary, ensure_ascii=False)}")
    print(f"[collect] 次: uv run build_dataset.py --rollouts {out_dir}")


if __name__ == "__main__":
    main()
