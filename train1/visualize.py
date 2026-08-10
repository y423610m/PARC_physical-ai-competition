#!/usr/bin/env python
"""ポリシーのロールアウトを動画 + 軌道プロットで可視化する。

依存関係の衝突を避けるため、本スクリプトは **PARC2026_pre の評価 venv** で動かし、
ポリシーには HTTP で接続する（本番評価と同じ構図）。

    # ターミナル 1（train0 venv）: サーバー起動
    cd train0 && uv run policy_server.py --port 8000

    # ターミナル 2（評価 venv）:
    cd PARC2026_pre && source env.sh
    python ../train0/visualize.py --task <task_id> --episodes 1

出力: train0/viz/<task>_ep<N>.mp4 と <task>_ep<N>_trajectory.png
"""

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARC_ROOT = HERE.parent / "PARC2026_pre"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-url", default="http://localhost:8000")
    p.add_argument("--task", default=None, help="タスク名（省略時は最初のタスク）")
    p.add_argument("--list-tasks", action="store_true", help="タスク一覧を表示して終了")
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--camera", type=int, default=128, help="描画解像度（本番は 128）")
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--out", type=Path, default=HERE / "viz")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ["LIBERO_EVAL_CAMERA"] = str(args.camera)  # pipeline.config が import 時に読む

    for path in (str(PARC_ROOT), str(PARC_ROOT / "LIBERO-plus"), str(PARC_ROOT / "compe")):
        if path not in sys.path:
            sys.path.insert(0, path)

    import cv2
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    from libero_naming import base_bddl, instruction_for
    from pipeline.config import EvalConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest
    from pipeline.remote_policy import RemotePolicyClient

    config = EvalConfig(seed=args.seed, max_steps_per_episode=args.max_steps)
    manager = EnvironmentManager(config)
    task_infos = manager.get_task_infos("libero_t1")

    if args.list_tasks:
        for t in task_infos:
            print(f"{t.name}\n    {t.language}")
        return

    if args.task:
        matches = [t for t in task_infos if t.name == args.task]
        if not matches:
            raise SystemExit(
                f"タスクが見つかりません: {args.task}\n候補:\n  "
                + "\n  ".join(t.name for t in task_infos)
            )
        task = matches[0]
    else:
        task = task_infos[0]

    print(f"タスク: {task.name}\n指示: {task.language}")

    policy = RemotePolicyClient(server_url=args.server_url)
    policy.wait_for_server()

    args.out.mkdir(parents=True, exist_ok=True)
    env = manager.create_env(task)
    obj_of_interest = parse_obj_of_interest(base_bddl(task.bddl_file))
    init_states = np.asarray(task.init_states)

    try:
        for ep in range(args.episodes):
            env.reset()
            env.sim.set_state_from_flattened(init_states[ep % len(init_states)])
            env.sim.forward()

            dummy = np.zeros(env.robots[0].action_dim)
            for _ in range(10):
                obs, _, _, _ = env.step(dummy)

            # 衝突判定（rollout.py と同じ: 対象外物体の変位 > 1mm）
            object_init_pos = {
                k[:-4]: np.asarray(obs[k]).copy()
                for k in obs
                if k.endswith("_pos")
                and not k.startswith("robot0")
                and not k.endswith("_to_robot0_eef_pos")
                and k[:-4] not in obj_of_interest
            }
            max_disp: dict[str, float] = {}

            policy.reset(instruction=instruction_for(task.bddl_file) or task.language, seed=args.seed + ep)

            frames = []
            ee_positions, gripper_log, actions_log = [], [], []
            done = False
            t0 = time.time()

            for step in range(args.max_steps):
                frames.append(obs["agentview_image"][::-1].copy())
                action = policy.get_action(obs)
                obs, reward, done, info = env.step(action)

                ee_positions.append(obs["robot0_eef_pos"].copy())
                gripper_log.append(obs["robot0_gripper_qpos"].copy())
                actions_log.append(action.copy())
                for name, p0 in object_init_pos.items():
                    cur = obs.get(name + "_pos")
                    if cur is not None:
                        d = float(np.sum(np.abs(np.asarray(cur) - p0)))
                        max_disp[name] = max(max_disp.get(name, 0.0), d)

                if (step + 1) % 50 == 0:
                    print(f"  step {step + 1}/{args.max_steps} ({time.time() - t0:.1f}s)")
                if done:
                    break

            frames.append(obs["agentview_image"][::-1].copy())
            collided = any(d > 0.001 for d in max_disp.values())
            success = bool(done) and not collided
            worst = max(max_disp.items(), key=lambda kv: kv[1], default=("-", 0.0))
            print(
                f"エピソード {ep}: {'成功' if success else '失敗'} "
                f"(goal={bool(done)}, collision={collided}, steps={len(actions_log)}, "
                f"最大変位 {worst[0]}={worst[1] * 1000:.1f}mm)"
            )

            stem = f"{task.name}_ep{ep}"

            # --- 動画 ---
            video_path = args.out / f"{stem}.mp4"
            h, w = frames[0].shape[:2]
            scale = max(1, 512 // w)
            writer = cv2.VideoWriter(
                str(video_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                args.fps,
                (w * scale, h * scale),
            )
            for f in frames:
                img = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                if scale > 1:
                    img = cv2.resize(img, (w * scale, h * scale), interpolation=cv2.INTER_NEAREST)
                writer.write(img)
            writer.release()
            print(f"  動画: {video_path}")

            # --- 軌道プロット ---
            ee = np.asarray(ee_positions)
            acts = np.asarray(actions_log)
            grip = np.asarray(gripper_log)
            fig = plt.figure(figsize=(12, 8))
            fig.suptitle(f"{task.name} ep{ep} — {'success' if success else 'fail'}")

            ax = fig.add_subplot(2, 2, 1, projection="3d")
            ax.plot(ee[:, 0], ee[:, 1], ee[:, 2])
            ax.scatter(*ee[0], color="green", label="start")
            ax.scatter(*ee[-1], color="red", label="end")
            ax.set_title("EE position")
            ax.legend()

            ax = fig.add_subplot(2, 2, 2)
            for i, label in enumerate(["x", "y", "z"]):
                ax.plot(ee[:, i], label=label)
            ax.set_title("EE position vs step")
            ax.legend()

            ax = fig.add_subplot(2, 2, 3)
            for i, label in enumerate(["dx", "dy", "dz", "droll", "dpitch", "dyaw", "grip"]):
                ax.plot(acts[:, i], label=label, alpha=0.7)
            ax.set_title("actions")
            ax.legend(fontsize=7, ncol=2)

            ax = fig.add_subplot(2, 2, 4)
            ax.plot(grip)
            ax.set_title("gripper qpos")

            fig.tight_layout()
            plot_path = args.out / f"{stem}_trajectory.png"
            fig.savefig(plot_path, dpi=120)
            plt.close(fig)
            print(f"  軌道: {plot_path}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
