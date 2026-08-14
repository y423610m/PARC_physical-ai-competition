#!/usr/bin/env python
"""DPO 風の対照学習で「衝突に罰則を与える」fine-tune を行う。

rejection sampling（衝突エピソードを学習データから除外）には罰則勾配が無い。
本スクリプトは flow-matching 向けの DPO 変種を実装する:

    d    = β・[ (L_pos − L_pos_ref) − (L_neg − L_neg_ref) ]   （サンプル毎）
    loss = softplus(d).mean() + α・L_pos.mean()

- L_* は SmolVLA の flow-matching 損失（policy.forward(..., reduction="none")）
- ref はベースモデル（凍結）。参照アンカーによりベースからの逸脱を抑える
  （逸脱こそが本番劣化の主因という実測に基づく設計）
- 正例 = clean 成功、負例 = **ゴール達成したが衝突**（build_dpo_dataset.py 参照）
- LoRA（expert のみ）で学習し、マージ済みモデルを --merged-dir に保存

    uv run train_dpo.py --pos datasets/dpo_r1_pos --neg datasets/dpo_r1_neg
"""

import argparse
import dataclasses
import shutil
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent

from fetch_base_model import fetch_base_model  # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pos", type=Path, required=True, help="正例 LeRobot データセット")
    p.add_argument("--neg", type=Path, required=True, help="負例 LeRobot データセット")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch-size", type=int, default=2, help="正例/負例それぞれのバッチサイズ")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--beta", type=float, default=1.0, help="DPO 温度（選好差の重み）")
    p.add_argument("--alpha", type=float, default=1.0, help="BC アンカー項（正例の模倣を維持）")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--log-freq", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--merged-dir", type=Path, default=HERE / "model_weights" / "model")
    p.add_argument("--init-dir", type=Path, default=None,
                   help="学習開始の重みディレクトリ（省略時はベースモデル）")
    p.add_argument("--ref-dir", type=Path, default=None,
                   help="参照アンカーの重みディレクトリ（省略時はベースモデル）")
    return p.parse_args()


def make_dataset(root: Path, policy_cfg):
    from lerobot.datasets.factory import resolve_delta_timestamps
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata(repo_id=f"local/{root.name}", root=root)
    delta_timestamps = resolve_delta_timestamps(policy_cfg, meta)
    return LeRobotDataset(
        repo_id=f"local/{root.name}", root=root, delta_timestamps=delta_timestamps
    )


def cycle(loader):
    while True:
        yield from loader


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise SystemExit("GPU が必要です")

    from torch.utils.tensorboard import SummaryWriter

    from lerobot.configs import PreTrainedConfig
    from lerobot.configs.default import PeftConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from lerobot.policies.factory import make_policy, make_pre_post_processors
    from safetensors import safe_open

    base = fetch_base_model()
    init_dir = args.init_dir or base
    ref_dir = args.ref_dir or base
    pos_meta = LeRobotDatasetMetadata(repo_id=f"local/{args.pos.name}", root=args.pos)

    def load_policy(src):
        cfg = PreTrainedConfig.from_pretrained(src)
        cfg.pretrained_path = str(src)
        cfg.device = device
        cfg.input_features = {}
        cfg.output_features = {}
        return make_policy(cfg, ds_meta=pos_meta), cfg

    print(f"[dpo] init={init_dir} ref={ref_dir}", flush=True)
    policy, cfg = load_policy(init_dir)
    ref_policy, _ = load_policy(ref_dir)
    ref_policy.eval()
    for p_ in ref_policy.parameters():
        p_.requires_grad_(False)

    peft_overrides = dataclasses.asdict(
        PeftConfig(method_type="LORA", r=args.lora_r, lora_alpha=args.lora_alpha)
    )
    policy = policy.wrap_with_peft(peft_cli_overrides=peft_overrides)
    policy.to(device)
    ref_policy.to(device)

    # 学習時と同じ流儀の前処理（正例データセットの統計で正規化）
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=str(base),
        preprocessor_overrides={
            "device_processor": {"device": device},
            "normalizer_processor": {
                "stats": pos_meta.stats,
                "features": {**cfg.input_features, **cfg.output_features},
                "norm_map": cfg.normalization_mapping,
            },
            "rename_observations_processor": {"rename_map": {}},
        },
        postprocessor_overrides={
            "unnormalizer_processor": {
                "stats": pos_meta.stats,
                "features": cfg.output_features,
                "norm_map": cfg.normalization_mapping,
            },
        },
    )

    pos_ds = make_dataset(args.pos, cfg)
    neg_ds = make_dataset(args.neg, cfg)
    print(f"[dpo] 正例 {pos_ds.num_episodes} ep / 負例 {neg_ds.num_episodes} ep", flush=True)
    dl_kwargs = dict(
        batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    pos_iter = cycle(DataLoader(pos_ds, **dl_kwargs))
    neg_iter = cycle(DataLoader(neg_ds, **dl_kwargs))

    trainable = [p_ for p_ in policy.parameters() if p_.requires_grad]
    n_learn = sum(p_.numel() for p_ in trainable)
    print(f"[dpo] 学習パラメータ: {n_learn/1e3:.0f}K", flush=True)
    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.steps, eta_min=args.lr * 0.1)

    tb_dir = HERE / "outputs" / "tb" / time.strftime("dpo_%Y%m%d_%H%M%S")
    writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"[dpo] TensorBoard: {tb_dir}", flush=True)

    def per_sample_loss(model, batch, grad: bool):
        ctx = torch.enable_grad() if grad else torch.no_grad()
        with ctx:
            out = model.forward(batch, reduction="none")
        loss = out[0] if isinstance(out, tuple) else out["loss"]
        # (B, ...) → (B,) に集約
        return loss.reshape(loss.shape[0], -1).mean(dim=1)

    policy.train()
    t0 = time.time()
    for step in range(1, args.steps + 1):
        bp = preprocessor(next(pos_iter))
        bn = preprocessor(next(neg_iter))

        lp = per_sample_loss(policy, bp, grad=True)
        ln = per_sample_loss(policy, bn, grad=True)
        lpr = per_sample_loss(ref_policy, bp, grad=False)
        lnr = per_sample_loss(ref_policy, bn, grad=False)

        k = min(lp.shape[0], ln.shape[0])
        d = args.beta * ((lp[:k] - lpr[:k]) - (ln[:k] - lnr[:k]))
        loss = F.softplus(d).mean() + args.alpha * lp.mean()

        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optim.step()
        sched.step()

        if step % args.log_freq == 0 or step == 1:
            margin = (ln[:k] - lp[:k]).mean().item()
            writer.add_scalar("dpo/loss", loss.item(), step)
            writer.add_scalar("dpo/loss_pos", lp.mean().item(), step)
            writer.add_scalar("dpo/loss_neg", ln.mean().item(), step)
            writer.add_scalar("dpo/margin_neg_minus_pos", margin, step)
            writer.add_scalar("dpo/lr", sched.get_last_lr()[0], step)
            writer.flush()
            print(
                f"[dpo] step {step}/{args.steps} loss={loss.item():.4f} "
                f"L+={lp.mean().item():.4f} L-={ln.mean().item():.4f} "
                f"margin={margin:.4f} ({time.time()-t0:.0f}s)",
                flush=True,
            )
    writer.close()

    # ---- マージ（LoRA → ベース重みへ）と保存（train.py の merge と同じ後処理）----
    print("[dpo] LoRA をマージして保存", flush=True)
    merged = policy.merge_and_unload()

    _DTYPES = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    with safe_open(Path(base) / "model.safetensors", framework="pt", device="cpu") as f:
        base_dtype = {k: _DTYPES[str(f.get_slice(k).get_dtype())] for k in f.keys()}
    restored = 0
    for name, param in list(merged.named_parameters()) + list(merged.named_buffers()):
        want = base_dtype.get(name)
        if want is not None and param.dtype != want:
            param.data = param.data.to(want)
            restored += 1
    print(f"[dpo] {restored} テンソルをベース dtype に復元", flush=True)

    merged = merged.to("cpu")
    merged.config.use_peft = False
    merged.config.pretrained_path = None
    merged.config.device = None
    shutil.rmtree(args.merged_dir, ignore_errors=True)
    args.merged_dir.mkdir(parents=True)
    merged.save_pretrained(args.merged_dir)
    preprocessor.save_pretrained(args.merged_dir)
    postprocessor.save_pretrained(args.merged_dir)
    for path in args.merged_dir.rglob("*"):
        if path.is_file():
            path.chmod(0o644)
    print(f"[dpo] 完了: {args.merged_dir}")


if __name__ == "__main__":
    main()
