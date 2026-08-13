#!/usr/bin/env python
"""collect.py が保存した成功エピソード（.npz）を LeRobot データセットに変換する。

train0 venv で実行する:

    uv run build_dataset.py --rollouts rollouts/<日時> [rollouts/<別の日時> ...]
    uv run train.py --resume --dataset-root datasets/<name>   # 変換後の学習

特徴量の名前・形式はベースモデル（observation.images.front/wrist, 8 次元 state）に合わせる。
state は policy_server.MyPolicy と同じ [eef_pos(3), 軸角(3), gripper_qpos(2)]。
"""

import argparse
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from policy_server import _quat2axisangle  # noqa: E402  同一の状態構成を保証する

FPS = 20  # LIBERO の control_freq


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rollouts", type=Path, nargs="+", required=True,
                   help="collect.py の出力ディレクトリ（複数可）")
    p.add_argument("--out", type=Path, default=None,
                   help="データセット保存先（既定: datasets/rl_<日時>）")
    p.add_argument(
        "--rephrase-p", type=float, default=0.0,
        help="指示文をルールベースで言い換える確率（エピソード単位・決定的）。0 で無効",
    )
    p.add_argument("--include-failures", action="store_true",
                   help="fail エピソードも含める（通常は使わない）")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    out = args.out or (HERE / "datasets" / time.strftime("rl_%Y%m%d_%H%M%S"))

    episodes = []
    for root in args.rollouts:
        pattern = "ep*.npz" if args.include_failures else "ep*_ok.npz"
        episodes.extend(sorted(root.rglob(pattern)))
    if not episodes:
        raise SystemExit(f"エピソードが見つかりません: {args.rollouts}")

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
        repo_id=f"local/{out.name}",
        fps=FPS,
        features=features,
        root=out,
        use_videos=True,
    )

    rephrased = 0
    for i, npz_path in enumerate(episodes):
        ep = np.load(npz_path, allow_pickle=True)
        instruction = str(ep["instruction"])
        if args.rephrase_p > 0:
            from instruction_bank import rephrase as paraphrase

            # seed はフルパスから導出（ファイル名だけではタスク間で衝突し決定が相関する）
            new_instruction = paraphrase(instruction, str(npz_path), args.rephrase_p)
            if new_instruction != instruction:
                rephrased += 1
                instruction = new_instruction
        n = len(ep["actions"])
        for t in range(n):
            state = np.concatenate([
                ep["eef_pos"][t],
                _quat2axisangle(ep["eef_quat"][t]).astype(np.float32),
                ep["gripper_qpos"][t],
            ]).astype(np.float32)
            dataset.add_frame({
                # 学習データは HuggingFaceVLA/libero のカメラ規約（180°回転）で保存する。
                # 推論時は MyPolicy._img() が同じ回転を適用するため、整合が取れる。
                "observation.images.front": ep["front"][t][::-1, ::-1].copy(),
                "observation.images.wrist": ep["wrist"][t][::-1, ::-1].copy(),
                "observation.state": state,
                "action": ep["actions"][t].astype(np.float32),
                "task": instruction,
            })
        dataset.save_episode()
        print(f"[dataset] {i + 1}/{len(episodes)}: {npz_path.name} ({n} frames)", flush=True)

    dataset.finalize()
    print(f"[dataset] 完了: {out}  ({len(episodes)} エピソード, 言い換え {rephrased})")
    print(f"[dataset] 次: uv run train.py --resume --dataset-root {out}")


if __name__ == "__main__":
    main()
