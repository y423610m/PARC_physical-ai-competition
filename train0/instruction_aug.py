"""指示文の言い換え拡張（ルールベース・決定的）。

学習データの 'task' 文字列を一定確率で言い換え、指示文表現への頑健性を付ける。
エピソードごとに決定的（seed_key から導出）なので再現可能。
"""

from __future__ import annotations

import hashlib
import random
import re

_SYNONYMS: list[tuple[str, list[str]]] = [
    (r"\bpick up the\b", ["pick up the", "grab the", "take the", "lift the"]),
    (r"\bpick the\b", ["pick the", "grab the", "take the"]),
    (r"\bplace it on\b", ["place it on", "put it on", "set it on"]),
    (r"\bplace it in\b", ["place it in", "put it in", "drop it into"]),
    (r"\bput the\b", ["put the", "place the", "set the"]),
    (r"\bon top of\b", ["on top of", "onto"]),
    # 場所を表す "on the X" / "in the X" は置換しない（"bowl on the stove" のような
    # 位置指定を "onto" に変えると英語として壊れるため、動詞句のみを対象にする）
    (r"\bopen the\b", ["open the", "pull open the"]),
    (r"\bclose the\b", ["close the", "push shut the"]),
    (r"\bturn on the\b", ["turn on the", "switch on the"]),
]


def paraphrase(instruction: str, seed_key: str, p: float = 0.5) -> str:
    """確率 p で instruction を言い換える（seed_key ごとに決定的）。"""
    if p <= 0:
        return instruction
    rng = random.Random(hashlib.sha256(seed_key.encode()).hexdigest())
    if rng.random() >= p:
        return instruction
    out = instruction
    for pat, alts in _SYNONYMS:
        if re.search(pat, out):
            out = re.sub(pat, rng.choice(alts), out, count=1)
    return out
