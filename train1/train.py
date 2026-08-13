#!/usr/bin/env python
"""SmolVLA を LoRA で追加学習し、マージ済みモデルを model_weights/model に保存する。

examples/smolvla_libero_spatial_lora.ipynb をローカル実行用に script 化したもの。
train0 の venv（uv）で実行する:

    uv run train.py                          # 既定: Spatial 10 タスク × 5 ep, 3000 steps
    uv run train.py --steps 5000 --batch-size 4 --episodes-per-task 10
    uv run train.py --merge-only             # 学習済み checkpoint のマージだけやり直す

流れ:
    1. lerobot/smolvla_libero_plus（ピン止め revision）を初期重みとして取得
    2. lerobot/libero_plus データセットから対象タスクのエピソードを等間隔選択
    3. lerobot-train で LoRA 学習（expert のみ、vision encoder は凍結）
    4. LoRA を元重みにマージし、通常の LeRobot モデルとして model_weights/model に保存
       → そのまま policy_server.py が読み込み、zip すれば提出物になる
"""

import argparse
import gc
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

from fetch_base_model import (  # noqa: E402
    VLM_REPO,
    fetch_base_model,
    install_vlm_assets,
)

DATASET_REPO = "lerobot/libero_plus"
DATASET_REVISION = "f3f49f426d75030177b18778374005bc12ccd588"

# 既定の学習タスク（notebook と同じ LIBERO-Spatial の 10 タスク）。
# T1 の example タスクは spatial/object/goal 由来なので、伸ばす場合はここを拡げる。
DEFAULT_TASKS = [
    "pick up the black bowl from table center and place it on the plate",
    "pick up the black bowl next to the cookie box and place it on the plate",
    "pick up the black bowl next to the plate and place it on the plate",
    "pick up the black bowl next to the ramekin and place it on the plate",
    "pick up the black bowl on the cookie box and place it on the plate",
    "pick up the black bowl on the ramekin and place it on the plate",
    "pick up the black bowl on the stove and place it on the plate",
    "pick up the black bowl on the wooden cabinet and place it on the plate",
    "pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate",
    "pick up the black bowl between the plate and the ramekin and place it on the plate",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--final-lr", type=float, default=3e-5)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--episodes-per-task", type=int, default=5)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-freq", type=int, default=100)
    p.add_argument(
        "--save-freq", type=int, default=5000,
        help="checkpoint 保存間隔（steps）。長時間の学習でクラッシュしても途中から拾えるようにする",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--tasks-file", type=Path, default=None,
        help="学習タスク名（1 行 1 タスク）のファイル。省略時は Spatial 10 タスク",
    )
    p.add_argument("--output-dir", type=Path, default=HERE / "outputs" / "lora")
    p.add_argument(
        "--merged-dir", type=Path, default=HERE / "model_weights" / "model",
        help="マージ済みモデルの保存先（policy_server.py が読む場所）",
    )
    p.add_argument("--merge-only", action="store_true", help="既存 checkpoint のマージのみ実行")
    p.add_argument("--cpu", action="store_true", help="GPU なしでも実行を許可（デバッグ用・非常に遅い）")
    p.add_argument("--image-transforms", action="store_true",
                   help="学習時の画像拡張（ColorJitter 等）を有効化 — ドメインランダム化の追加")
    p.add_argument(
        "--resume", action="store_true",
        help="--merged-dir（既定: model_weights/model）の既存重みを初期値として継続学習する"
             "（指定しなければ毎回ベースモデルからやり直す）",
    )
    p.add_argument(
        "--init-weights", type=Path, default=None,
        help="学習の初期重みディレクトリを直接指定する（--resume より優先）",
    )
    p.add_argument(
        "--dataset-root", type=Path, default=None,
        help="ローカルの LeRobot データセット（build_dataset.py の出力）で学習する。"
             "指定時は全エピソードを使い、HF データセットの選択は行わない",
    )
    return p.parse_args()


def stage_init_weights(src: Path, staging: Path) -> Path:
    """継続学習の初期重みを outputs 配下へ退避する。

    マージ工程が --merged-dir を消して書き直すため、model_weights/model を
    そのまま初期値に使うと学習中に元重みが失われるリスクがある。コピーで分離する。
    """
    required = ["config.json", "model.safetensors"]
    for name in required:
        if not (src / name).is_file():
            raise SystemExit(f"初期重みが不完全です（{src / name} がない）")
    shutil.rmtree(staging, ignore_errors=True)
    shutil.copytree(src, staging)
    return staging


def check_gpu(allow_cpu: bool) -> None:
    import torch

    if torch.cuda.is_available():
        print(f"[train] GPU: {torch.cuda.get_device_name(0)}")
        return
    if allow_cpu:
        print("[train] WARNING: GPU が使えないため CPU で実行します（非常に遅い）")
        return
    raise SystemExit(
        "GPU が使えません（nvidia-smi を確認。driver mismatch なら再起動）。"
        " どうしても CPU で回す場合は --cpu を付ける。"
    )


def select_episodes(task_names: list[str], per_task: int) -> list[int]:
    """データセットのメタデータから、各タスクのエピソードを等間隔に選ぶ。"""
    import re

    from lerobot.datasets.dataset_metadata import LeRobotDatasetMetadata

    def normalize(value: str) -> str:
        value = value.lower().replace("_", " ")
        value = re.sub(r"[^a-z0-9 ]+", " ", value)
        return re.sub(r"\s+", " ", value).strip()

    def task_name_from_cell(value) -> str:
        if isinstance(value, str):
            return value
        try:
            if len(value) > 0:
                return str(value[0])
        except TypeError:
            pass
        return str(value)

    meta = LeRobotDatasetMetadata(DATASET_REPO, revision=DATASET_REVISION)
    task_to_episodes: dict[str, list[int]] = defaultdict(list)
    for ep_index, task_cell in enumerate(meta.episodes["tasks"]):
        task_to_episodes[task_name_from_cell(task_cell)].append(int(ep_index))

    by_normalized = {normalize(name): name for name in task_to_episodes}

    selected: list[int] = []
    for name in task_names:
        actual = by_normalized.get(normalize(name))
        if actual is None:
            raise SystemExit(f"データセットにタスクが見つかりません: {name!r}")
        eps = task_to_episodes[actual]
        count = min(per_task, len(eps))
        if count == 1:
            picks = [eps[0]]
        else:
            picks = [eps[round(i * (len(eps) - 1) / (count - 1))] for i in range(count)]
        selected.extend(picks)

    selected = sorted(set(selected))
    print(f"[train] 学習データ: {len(task_names)} タスク / {len(selected)} エピソード")
    return selected


def dataset_args(args: argparse.Namespace, episodes: list[int] | None) -> list[str]:
    if args.dataset_root:
        import json as _json

        info = args.dataset_root / "meta" / "info.json"
        if not info.is_file():
            raise SystemExit(f"LeRobot データセットが見つかりません: {args.dataset_root}")
        repo_id = _json.loads(info.read_text()).get("repo_id", f"local/{args.dataset_root.name}")
        return [
            f"--dataset.repo_id={repo_id}",
            f"--dataset.root={args.dataset_root}",
        ]
    return [
        f"--dataset.repo_id={DATASET_REPO}",
        f"--dataset.revision={DATASET_REVISION}",
        f"--dataset.episodes=[{','.join(map(str, episodes))}]",
    ]


def run_training(args: argparse.Namespace, base_model: Path, episodes: list[int] | None) -> None:
    import torch

    lerobot_train = shutil.which("lerobot-train")
    command = [lerobot_train] if lerobot_train else [
        sys.executable, "-m", "lerobot.scripts.lerobot_train",
    ]
    command += [
        f"--policy.path={base_model}",
        f"--policy.vlm_model_name={VLM_REPO}",
        "--policy.push_to_hub=false",
        "--policy.repo_id=null",
        "--policy.input_features=null",
        "--policy.output_features=null",
        "--policy.empty_cameras=0",
        "--policy.freeze_vision_encoder=true",
        "--policy.train_expert_only=true",
        f"--policy.optimizer_lr={args.lr}",
        f"--policy.scheduler_decay_lr={args.final_lr}",
        f"--policy.scheduler_warmup_steps={args.warmup_steps}",
        f"--policy.scheduler_decay_steps={args.steps}",
        *dataset_args(args, episodes),
        "--dataset.use_imagenet_stats=false",
        *(["--dataset.image_transforms.enable=true"] if args.image_transforms else []),
        "--dataset.video_backend=torchcodec",
        f"--output_dir={args.output_dir}",
        "--job_name=train0_smolvla_lora",
        f"--steps={args.steps}",
        f"--batch_size={args.batch_size}",
        f"--num_workers={args.num_workers}",
        "--env_eval_freq=0",
        "--eval_steps=0",
        f"--seed={args.seed}",
        "--save_checkpoint=true",
        f"--save_freq={min(args.save_freq, args.steps)}",
        "--save_checkpoint_to_hub=false",
        f"--log_freq={args.log_freq}",
        "--wandb.enable=false",
        "--peft.method_type=LORA",
        f"--peft.r={args.lora_r}",
        f"--peft.lora_alpha={args.lora_alpha}",
    ]

    import os

    env = dict(
        os.environ,
        ACCELERATE_MIXED_PRECISION=(
            "bf16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "no"
        ),
        PYTHONUNBUFFERED="1",
        TOKENIZERS_PARALLELISM="false",
        # xet バックエンドはこの回線で CAS エラーを繰り返すため通常 HTTP に固定する
        HF_HUB_DISABLE_XET="1",
    )
    # torchcodec は FFmpeg の共有ライブラリを必要とする（pixi global install ffmpeg で供給）
    ffmpeg_lib = Path.home() / ".pixi" / "envs" / "ffmpeg" / "lib"
    if ffmpeg_lib.is_dir():
        env["LD_LIBRARY_PATH"] = f"{ffmpeg_lib}:{env.get('LD_LIBRARY_PATH', '')}"

    shutil.rmtree(args.output_dir, ignore_errors=True)
    print(f"[train] lerobot-train 開始: {args.steps} steps, batch={args.batch_size}")
    print(
        "[train] データセット準備中… 初回は選択エピソードの動画ダウンロードに時間がかかる"
        "（進捗の目安: du -sh ~/.cache/huggingface/lerobot）。"
        "最初のメトリクスは step 100 で出る。",
        flush=True,
    )

    # lerobot-train のログ行（step:... loss:... grdn:... lr:...）を TensorBoard に転記する
    import re as _re

    from torch.utils.tensorboard import SummaryWriter

    tb_dir = HERE / "outputs" / "tb" / time.strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"[train] TensorBoard: {tb_dir}  （pixi run tb で閲覧）")
    metric_re = _re.compile(
        r"step:(\d+).*?loss:([\d.eE+-]+).*?grdn:([\d.eE+-]+).*?lr:([\d.eE+-]+)"
        r"(?:.*?smp/s:([\d.]+))?(?:.*?mem_gb:([\d.]+))?"
    )

    proc = subprocess.Popen(
        command, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    raw_log = open(tb_dir / "lerobot_train_raw.log", "w")
    try:
        for raw_line in proc.stdout:
            raw_log.write(raw_line)
            line = raw_line.rsplit("\r", 1)[-1]  # tqdm の \r チャンクは最後だけ見る
            m = metric_re.search(line)
            if m:
                step = int(m.group(1))
                writer.add_scalar("train/loss", float(m.group(2)), step)
                writer.add_scalar("train/grad_norm", float(m.group(3)), step)
                writer.add_scalar("train/lr", float(m.group(4)), step)
                if m.group(5):
                    writer.add_scalar("train/samples_per_sec", float(m.group(5)), step)
                if m.group(6):
                    writer.add_scalar("train/vram_gb", float(m.group(6)), step)
                writer.flush()
                print(
                    f"[train] step {step}/{args.steps}  loss={m.group(2)}  lr={m.group(4)}",
                    flush=True,
                )
            elif "ERROR" in line or "Traceback" in line:
                print(line, end="")
    finally:
        writer.close()
        raw_log.close()

    if proc.wait() != 0:
        raise subprocess.CalledProcessError(proc.returncode, command)
    print("[train] 学習完了")


def merge_lora(args: argparse.Namespace, base_model: Path) -> None:
    """最終 checkpoint の LoRA を元重みへマージし、提出用モデルとして保存する。"""
    import torch
    from peft import PeftModel
    from safetensors import safe_open

    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    # lerobot は checkpoints/last を最新 checkpoint へのリンクとして保持する。
    # 途中クラッシュした学習でも --merge-only で最後の checkpoint を拾えるようにする。
    checkpoints_dir = args.output_dir / "checkpoints"
    checkpoint = checkpoints_dir / "last" / "pretrained_model"
    if not (checkpoint / "adapter_model.safetensors").is_file():
        checkpoint = checkpoints_dir / f"{args.steps:06d}" / "pretrained_model"
    if not (checkpoint / "adapter_model.safetensors").is_file():
        raise SystemExit(f"LoRA checkpoint が見つかりません: {checkpoints_dir}")

    gc.collect()

    config = PreTrainedConfig.from_pretrained(checkpoint)
    config.device = "cpu"
    config.pretrained_path = str(base_model)
    config.use_peft = False

    base_policy = SmolVLAPolicy.from_pretrained(base_model, config=config, strict=False)
    peft_policy = PeftModel.from_pretrained(
        base_policy, checkpoint, is_trainable=False, torch_device="cpu"
    )
    merged = peft_policy.merge_and_unload(safe_merge=True)

    # マージで fp32 へ昇格したテンソルをベースの dtype（大半 bf16）に戻す。
    # fp32 のままだと model.safetensors が約 300MB 肥大し、CPU 推論が遅くなって
    # /act の 10 秒制限に対するマージンを削るため。
    _DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with safe_open(base_model / "model.safetensors", framework="pt", device="cpu") as f:
        base_dtype = {k: _DTYPES[str(f.get_slice(k).get_dtype())] for k in f.keys()}
    restored = 0
    for name, param in list(merged.named_parameters()) + list(merged.named_buffers()):
        want = base_dtype.get(name)
        if want is not None and param.dtype != want:
            param.data = param.data.to(want)
            restored += 1
    if restored:
        print(f"[train] {restored} 個のテンソルをベースの dtype に復元（fp32 昇格の巻き戻し）")

    shutil.rmtree(args.merged_dir, ignore_errors=True)
    args.merged_dir.mkdir(parents=True)

    merged.config.use_peft = False
    merged.config.pretrained_path = None
    merged.config.push_to_hub = False
    merged.config.repo_id = None
    merged.config.device = None
    merged.config.load_vlm_weights = False
    merged.config.vlm_model_name = VLM_REPO
    merged.save_pretrained(args.merged_dir)

    for pattern in [
        "policy_preprocessor.json",
        "policy_preprocessor*.safetensors",
        "policy_postprocessor.json",
        "policy_postprocessor*.safetensors",
    ]:
        for path in checkpoint.glob(pattern):
            shutil.copy2(path, args.merged_dir / path.name)

    with safe_open(args.merged_dir / "model.safetensors", framework="pt", device="cpu") as f:
        if any("lora_" in key.lower() for key in f.keys()):
            raise SystemExit("マージ後も LoRA パラメータが残っています")

    # save_pretrained は tempfile 経由で 0600 のファイルを作る。採点サンドボックスは
    # root で unzip した後、権限を落とした別ユーザーでサーバーを起動するため、
    # world-readable でないとモデルが読めず 0 点になる（実サーバーで発覚した罠）。
    for path in args.merged_dir.rglob("*"):
        if path.is_file():
            path.chmod(0o644)

    del merged, peft_policy, base_policy
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[train] マージ済みモデルを保存: {args.merged_dir}")


def main() -> None:
    args = parse_args()

    task_names = DEFAULT_TASKS
    if args.tasks_file:
        task_names = [
            line.strip() for line in args.tasks_file.read_text().splitlines() if line.strip()
        ]

    if args.init_weights or args.resume:
        src = args.init_weights or args.merged_dir
        print(f"[train] 継続学習: 初期重み = {src}")
        base_model = stage_init_weights(src, HERE / "outputs" / "init_weights")
    else:
        print("[train] ベースモデル取得")
        base_model = fetch_base_model()

    if not args.merge_only:
        check_gpu(args.cpu)
        if args.dataset_root:
            episodes = None
            print(f"[train] ローカルデータセットで学習: {args.dataset_root}")
        else:
            episodes = select_episodes(task_names, args.episodes_per_task)
        run_training(args, base_model, episodes)

    merge_lora(args, base_model)

    vlm_dir = args.merged_dir.parent / "vlm"
    if not vlm_dir.is_dir():
        install_vlm_assets(vlm_dir)
        print(f"[train] VLM assets を同梱: {vlm_dir}")

    print(
        "\n[train] 完了。次のステップ:\n"
        "  1. uv run policy_server.py --port 8000   # サーバー起動\n"
        "  2. PARC2026_pre で: python -m pipeline --server-url http://localhost:8000"
        " --track track1 --n-episodes 2\n"
        "  3. zip -r submission.zip policy_server.py requirements.txt model_weights/\n"
        "  4. python ../PARC2026_pre/validate_submission.py submission.zip"
    )


if __name__ == "__main__":
    main()
