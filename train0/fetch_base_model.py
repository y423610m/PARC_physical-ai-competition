#!/usr/bin/env python
"""ベースモデル（lerobot/smolvla_libero_plus）を model_weights/ に配置する。

学習前の疎通確認（未学習ベースモデルでの提出テスト）と、学習の初期重みの両方に使う。
採点環境は外部通信不可のため、VLM のトークナイザ/プロセッサ一式も同梱する。

    uv run fetch_base_model.py            # model_weights/model + model_weights/vlm を作る
"""

import argparse
import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

HERE = Path(__file__).resolve().parent

BASE_MODEL_REPO = "lerobot/smolvla_libero_plus"
BASE_MODEL_REVISION = "7bb70aa5bc92b82c9239142775d3a173103567ff"

VLM_REPO = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"

MODEL_PATTERNS = [
    "config.json",
    "model.safetensors",
    "train_config.json",
    "policy_preprocessor.json",
    "policy_preprocessor*.safetensors",
    "policy_postprocessor.json",
    "policy_postprocessor*.safetensors",
]

# VLM は重み以外（config / tokenizer / processor）だけあればよい
# （policy 側の model.safetensors に VLM 重みが含まれ、load_vlm_weights=False で読む）
VLM_PATTERNS = [
    "*.json",
    "*.txt",
    "*.model",
    "tokenizer*",
    "processor*",
    "preprocessor*",
    "chat_template*",
]


def fetch_base_model() -> Path:
    """ベースモデルの snapshot を HF キャッシュに取得してパスを返す。"""
    return Path(
        snapshot_download(
            BASE_MODEL_REPO,
            revision=BASE_MODEL_REVISION,
            allow_patterns=MODEL_PATTERNS,
        )
    )


def install_model(src: Path, dst: Path) -> None:
    """モデル一式を dst にコピーする（既存は消して置き換える）。"""
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for pattern in MODEL_PATTERNS:
        for path in src.glob(pattern):
            shutil.copy2(path, dst / path.name)


def install_vlm_assets(dst: Path) -> Path:
    """VLM のトークナイザ/プロセッサ一式を dst にコピーする。

    キャッシュ済み snapshot には（他の工程が落とした）VLM の重み等も混在しうるため、
    copytree ではなくパターンに合うファイルだけを選んでコピーする。
    """
    src = Path(
        snapshot_download(
            VLM_REPO,
            allow_patterns=VLM_PATTERNS,
            ignore_patterns=["*.safetensors", "*.bin", "onnx/**"],
        )
    )
    shutil.rmtree(dst, ignore_errors=True)
    dst.mkdir(parents=True)
    for pattern in VLM_PATTERNS:
        for path in src.glob(pattern):
            if path.is_file() and not path.name.endswith((".safetensors", ".bin")):
                shutil.copy2(path, dst / path.name)

    # 画像プロセッサを PIL バックエンドに固定する。既定の torchvision バックエンドは
    # 採点側 venv の CPU torch と CUDA torchvision が混ざると起動に失敗するため、
    # torchvision を requirements から外し PIL 実装を使う。
    import json

    pre_cfg = dst / "preprocessor_config.json"
    if pre_cfg.is_file():
        cfg = json.loads(pre_cfg.read_text())
        cfg["image_processor_type"] = "SmolVLMImageProcessorPil"
        pre_cfg.write_text(json.dumps(cfg, indent=2))
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=HERE / "model_weights" / "model",
    )
    parser.add_argument(
        "--vlm-dir",
        type=Path,
        default=HERE / "model_weights" / "vlm",
    )
    args = parser.parse_args()

    print(f"[fetch] base model: {BASE_MODEL_REPO}@{BASE_MODEL_REVISION[:8]}")
    src = fetch_base_model()
    install_model(src, args.model_dir)
    print(f"[fetch]   -> {args.model_dir}")

    print(f"[fetch] VLM assets: {VLM_REPO}")
    install_vlm_assets(args.vlm_dir)
    print(f"[fetch]   -> {args.vlm_dir}")
    print("[fetch] done")


if __name__ == "__main__":
    main()
