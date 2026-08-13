"""ポリシーサーバー（train0: SmolVLA 提出用）

編集が必要なのは MyPolicy クラスの中身だけです。
それ以外のコード（サーバー部分、シリアライゼーション）は変更不可です。

ローカルテスト:
    pip install -r requirements.txt
    python policy_server.py                  # サーバー起動（port 8000）

    # 別ターミナルで評価実行（PARC2026_pre で source env.sh 済みのシェル）
    python -m pipeline --server-url http://localhost:8000 --track track1 --n-episodes 2
"""

import argparse
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path

import msgpack
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response


# ============================================================
# ポリシーのインターフェース定義（変更不可）
# MyPolicy が満たすべき get_action() / reset() の仕様を定める。
# ============================================================


class BasePolicy(ABC):
    """ポリシーの基底クラス。get_action() と reset() を実装してください。"""

    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """観測からアクションを推論する。

        Args:
            obs: 環境からの観測。以下のキーが含まれる:
                - "agentview_image": (128, 128, 3) uint8
                - "robot0_eye_in_hand_image": (128, 128, 3) uint8
                - "robot0_joint_pos": (7,) float
                - "robot0_eef_pos": (3,) float
                - "robot0_eef_quat": (4,) float
                - "robot0_gripper_qpos": (2,) float

        Returns:
            action: (7,) float32 — [dx, dy, dz, droll, dpitch, dyaw, gripper]
        """
        ...

    @abstractmethod
    def reset(self, instruction: str = "") -> None:
        """エピソード開始時に呼ばれる。内部状態をリセットしてください。

        Args:
            instruction: タスクの言語指示（例: "pick up the red mug and place it on the shelf"）
        """
        ...


# ============================================================
# ここを編集する（MyPolicy の中身だけを自分のモデルに置き換える）
# ============================================================

_HERE = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("MODEL_DIR", _HERE / "model_weights" / "model"))
VLM_DIR = Path(os.environ.get("VLM_DIR", _HERE / "model_weights" / "vlm"))


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) クォータニオン → 軸角ベクトル（robosuite 互換）。"""
    w = float(np.clip(quat[3], -1.0, 1.0))
    den = math.sqrt(max(1.0 - w * w, 0.0))
    if math.isclose(den, 0.0, abs_tol=1e-7):
        return np.zeros(3, dtype=np.float64)
    return np.asarray(quat[:3], dtype=np.float64) * (2.0 * math.acos(w) / den)


class MyPolicy(BasePolicy):
    """SmolVLA（LeRobot v0.6.0 形式）を model_weights/model から読み込んで推論する。

    - model_weights/model: マージ済み SmolVLA（学習前は lerobot/smolvla_libero_plus のコピー）
    - model_weights/vlm:   VLM のトークナイザ/プロセッサ一式（採点環境は外部通信不可のため同梱）

    action chunking は SmolVLAPolicy.select_action() 内部のキューに任せる。
    重い推論（VLM prefix + flow matching）はチャンク境界のリクエストでのみ走る。
    """

    def __init__(self):
        import sys

        # 同梱の lerobot（Python 3.10 互換パッチ済み v0.6.0）を優先して使う。
        # 採点環境の pip では lerobot==0.6.0 (requires-python>=3.12) が入らないため。
        vendor = _HERE / "vendor"
        if (vendor / "lerobot").is_dir() and str(vendor) not in sys.path:
            sys.path.insert(0, str(vendor))

        import torch
        from lerobot.configs import PreTrainedConfig
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        config = PreTrainedConfig.from_pretrained(MODEL_DIR)
        config.device = self.device
        config.load_vlm_weights = False  # VLM 重みは model.safetensors に含まれる
        if VLM_DIR.is_dir():
            config.vlm_model_name = str(VLM_DIR)

        # チャンクの前半だけ実行して再計画の頻度を上げる（既定 25 / chunk_size 50）。
        # ローカル A/B (n=10): 成功率 5%→65%、path length 半減。本番は GPU 推論のため
        # 再計画 2 倍のレイテンシコストは無視できる。0 で無効化。
        n_action_steps = int(os.environ.get("N_ACTION_STEPS", "25"))
        if n_action_steps > 0:
            config.n_action_steps = min(n_action_steps, config.chunk_size)


        self.policy = SmolVLAPolicy.from_pretrained(MODEL_DIR, config=config)
        self.policy.to(self.device)
        self.policy.eval()

        preprocessor_overrides = {"device_processor": {"device": self.device}}
        if VLM_DIR.is_dir():
            # 採点環境は外部通信不可のため、トークナイザも同梱の VLM assets から読む
            preprocessor_overrides["tokenizer_processor"] = {
                "tokenizer_name": str(VLM_DIR)
            }
        self.preprocessor, self.postprocessor = make_pre_post_processors(
            config,
            pretrained_path=str(MODEL_DIR),
            preprocessor_overrides=preprocessor_overrides,
        )

        self.agent_keys, self.wrist_key = self._resolve_image_keys(config)
        self.instruction = ""

        # 姿勢 6 次元への EMA ローパスフィルタ（チャンク境界のジャーク低減、既定 0.7）。
        # グリッパは開閉の即応性が必要なためフィルタしない。0 で無効化。
        # N_ACTION_STEPS=25 との組でローカル A/B: 成功率 75%、jerk -19%（n=10）。
        self.smooth_alpha = float(os.environ.get("SMOOTH_ALPHA", "0.7"))
        self._prev_action: np.ndarray | None = None

        # ACT 流の temporal ensembling: k ステップごとに 50 ステップのチャンクを推論し、
        # 現在時刻をカバーする全チャンクの予測を指数重み平均する。
        # 再計画の高頻度化（成功率）と平均化（jerk/SPARC）を同時に得る。GPU 前提。
        # 0 で無効（従来の select_action 経路）。
        self.ensemble_k = int(os.environ.get("ENSEMBLE_K", "0"))
        self.ensemble_m = float(os.environ.get("ENSEMBLE_M", "0.05"))
        self._chunks: list[tuple[int, np.ndarray]] = []  # (誕生ステップ, (50,7))
        self._t = 0

    def _smooth(self, action: np.ndarray) -> np.ndarray:
        if self.smooth_alpha <= 0 or self.smooth_alpha >= 1:
            return action
        if self._prev_action is not None:
            action = action.copy()
            action[:6] = (
                self.smooth_alpha * action[:6]
                + (1.0 - self.smooth_alpha) * self._prev_action[:6]
            )
        self._prev_action = action
        return action

    def _resolve_image_keys(self, config) -> tuple[list[str], str | None]:
        """モデルが期待する画像キーを決める。

        smolvla_libero_plus は前段の rename ステップで
        observation.images.front/wrist → camera1/camera2 に付け替えるため、
        入力キーは rename マップの「元」の名前で与える必要がある。
        rename マップが無い場合（自前で fine-tune したモデル等）は
        config.input_features の画像キーをそのまま使う。
        """
        import json

        candidates: list[str] = []
        pre_json = MODEL_DIR / "policy_preprocessor.json"
        if pre_json.is_file():
            for step in json.loads(pre_json.read_text()).get("steps", []):
                if step.get("registry_name") == "rename_observations_processor":
                    rename_map = step.get("config", {}).get("rename_map", {})
                    candidates = [k for k in rename_map if "image" in k]
        if not candidates:
            candidates = [k for k in config.input_features if "image" in k]
        candidates = [k for k in candidates if "empty" not in k]

        wrist = next(
            (
                k for k in candidates
                if any(s in k for s in ("wrist", "hand", "eye")) or k.endswith("2")
            ),
            None,
        )
        agent = [k for k in candidates if k != wrist]
        if not agent:
            raise RuntimeError(f"画像キーを解決できません: {candidates}")
        return agent, wrist

    def _img(self, arr: np.ndarray):
        # HuggingFaceVLA/libero のカメラ規約に合わせて 180° 回転する
        # （lerobot.processor.env_processor.LiberoProcessorStep と同一の処理）
        t = self.torch.from_numpy(np.ascontiguousarray(arr[::-1, ::-1]))
        return t.permute(2, 0, 1).float().unsqueeze(0) / 255.0

    def _state(self, obs: dict[str, np.ndarray]):
        state = np.concatenate(
            [
                np.asarray(obs["robot0_eef_pos"], dtype=np.float64),
                _quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64)),
                np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64),
            ]
        ).astype(np.float32)
        return self.torch.from_numpy(state).unsqueeze(0)

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        batch = {key: self._img(obs["agentview_image"]) for key in self.agent_keys}
        if self.wrist_key is not None:
            batch[self.wrist_key] = self._img(obs["robot0_eye_in_hand_image"])
        batch["observation.state"] = self._state(obs)
        batch["task"] = [self.instruction]  # lerobot_eval と同じくバッチ次元のリスト

        with self.torch.inference_mode():
            batch = self.preprocessor(batch)
            if self.ensemble_k > 0:
                if self._t % self.ensemble_k == 0:
                    chunk = self.policy.predict_action_chunk(batch)  # (1, 50, 7)
                    chunk = self.postprocessor(chunk)
                    arr = np.asarray(chunk.squeeze(0).float().cpu().numpy(), dtype=np.float32)
                    self._chunks.append((self._t, arr))
                horizon = self._chunks[0][1].shape[0] if self._chunks else 50
                self._chunks = [(b, c) for b, c in self._chunks if self._t - b < c.shape[0]]
                num = np.zeros(7, dtype=np.float64)
                den = 0.0
                for born, c in self._chunks:
                    age = self._t - born
                    w = float(np.exp(-self.ensemble_m * age))
                    num += w * c[age][:7]
                    den += w
                self._t += 1
                raw = (num / den).astype(np.float32)
                return self._smooth(raw)
            action = self.policy.select_action(batch)
            action = self.postprocessor(action)

        raw = np.asarray(action.squeeze(0).float().cpu().numpy()[:7], dtype=np.float32)
        return self._smooth(raw)

    def reset(self, instruction: str = "") -> None:
        self.instruction = instruction
        self.policy.reset()  # action chunk キューをクリア
        self._prev_action = None  # EMA フィルタもエピソード境界でリセット
        self._chunks = []
        self._t = 0


# ============================================================
# 以下は変更不可
# ============================================================


def deserialize_obs(data: bytes) -> dict[str, np.ndarray]:
    unpacked = msgpack.unpackb(data, raw=False)
    obs = {}
    for key, val in unpacked.items():
        arr = np.frombuffer(val["data"], dtype=np.dtype(val["dtype"]))
        obs[key] = arr.reshape(val["shape"]).copy()
    return obs


def serialize_action(action: np.ndarray) -> bytes:
    return msgpack.packb(
        {"data": action.astype(np.float32).tobytes()},
        use_bin_type=True,
    )


app = FastAPI(title="VLA Policy Server")
_policy: BasePolicy | None = None


def set_policy(policy: BasePolicy) -> None:
    global _policy
    _policy = policy


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
async def reset_policy(request: Request):
    body = await request.body()
    instruction = ""
    if body:
        import json
        data = json.loads(body)
        instruction = data.get("instruction", "")
    _policy.reset(instruction=instruction)
    return {"status": "ok"}


@app.post("/act")
async def act(request: Request):
    body = await request.body()
    obs = deserialize_obs(body)
    action = _policy.get_action(obs)
    return Response(
        content=serialize_action(action),
        media_type="application/x-msgpack",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    set_policy(MyPolicy())
    print(f"Policy server starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
