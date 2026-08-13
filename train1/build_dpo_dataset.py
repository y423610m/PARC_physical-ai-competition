#!/usr/bin/env python
"""DPO 用に正例/負例の 2 つの LeRobot データセットを作る。

- 正例: ゴール達成 かつ 無衝突（ep*_ok.npz）
- 負例: **ゴール達成したが衝突した**エピソード（goal=True, collided=True）
  — 「タスクはできるが衝突する」挙動こそが罰したい対象。単なる失敗は使わない。

    uv run build_dpo_dataset.py --rollouts rollouts/dpo_round1 --out datasets/dpo_r1
    → datasets/dpo_r1_pos / datasets/dpo_r1_neg
"""

import argparse
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from instruction_bank import rephrase as paraphrase  # noqa: E402
from policy_server import _quat2axisangle  # noqa: E402

FPS = 20


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, nargs="+", required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--rephrase-p", type=float, default=0.5, help="正例の指示文言い換え確率")
    p.add_argument("--neg-only", action="store_true", help="負例データセットのみ作る（正例は既存を使う）")
    return p.parse_args()


def classify(rollout_dirs: list[Path]) -> tuple[list[Path], list[Path]]:
    pos, neg = [], []
    for root in rollout_dirs:
        for npz_path in sorted(root.rglob("ep*.npz")):
            ep = np.load(npz_path, allow_pickle=True)
            if bool(ep["success"]):
                pos.append(npz_path)
            elif "goal" in ep.files and bool(ep["goal"]) and bool(ep["collided"]):
                neg.append(npz_path)
    return pos, neg


def build(episodes: list[Path], out: Path, rephrase_p: float) -> None:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    first = np.load(episodes[0], allow_pickle=True)
    h, w = first["front"].shape[1:3]
    features = {
        "observation.images.front": {
            "dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"],
        },
        "observation.images.wrist": {
            "dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"],
        },
        "observation.state": {"dtype": "float32", "shape": (8,), "names": None},
        "action": {"dtype": "float32", "shape": (7,), "names": None},
    }
    dataset = LeRobotDataset.create(
        repo_id=f"local/{out.name}", fps=FPS, features=features, root=out, use_videos=True,
    )
    for i, npz_path in enumerate(episodes):
        ep = np.load(npz_path, allow_pickle=True)
        instruction = str(ep["instruction"])
        if rephrase_p > 0:
            instruction = paraphrase(instruction, str(npz_path), rephrase_p)
        for t in range(len(ep["actions"])):
            state = np.concatenate([
                ep["eef_pos"][t],
                _quat2axisangle(ep["eef_quat"][t]).astype(np.float32),
                ep["gripper_qpos"][t],
            ]).astype(np.float32)
            dataset.add_frame({
                "observation.images.front": ep["front"][t][::-1, ::-1].copy(),
                "observation.images.wrist": ep["wrist"][t][::-1, ::-1].copy(),
                "observation.state": state,
                "action": ep["actions"][t].astype(np.float32),
                "task": instruction,
            })
        dataset.save_episode()
        if (i + 1) % 20 == 0:
            print(f"[dpo-dataset] {out.name}: {i + 1}/{len(episodes)}", flush=True)
    dataset.finalize()
    print(f"[dpo-dataset] 完了: {out} ({len(episodes)} エピソード)")


def main() -> None:
    args = parse_args()
    out = args.out or (HERE / "datasets" / time.strftime("dpo_%Y%m%d_%H%M%S"))
    pos, neg = classify(args.rollouts)
    print(f"[dpo-dataset] 正例 {len(pos)}, 負例（goal+collision）{len(neg)}")
    if not pos or not neg:
        raise SystemExit("正例または負例が不足しています（--keep-failures 付きで収集したか確認）")
    if not args.neg_only:
        build(pos, Path(str(out) + "_pos"), args.rephrase_p)
    build(neg, Path(str(out) + "_neg"), 0.0)  # 負例は挙動が対象のため言い換えない
    print(f"[dpo-dataset] 次: uv run train_dpo.py --pos {out}_pos --neg {out}_neg")


if __name__ == "__main__":
    main()
