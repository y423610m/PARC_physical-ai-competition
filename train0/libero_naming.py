"""LIBERO-plus のタスク名規約ヘルパー。

view/noise 摂動バリアントは bddl ファイルとして存在せず、
`<base>_view_<h>_<v>_<scale>_<rot>_<vert>_initstate_<n>[_noise_<m>].bddl`
という**仮想ファイル名**を環境側（LIBERO-plus env_wrapper.py:207）がパースして
合成する。ファイル読み出し・存在確認・指示文の取得はベース側を参照すること。

collect.py / visualize.py（train0・train1 両方）から共有する。
"""

from __future__ import annotations

import re
from pathlib import Path


def is_virtual_view_name(name: str) -> bool:
    """env_wrapper.py:207 と同一条件（両マーカー必須）で view 仮想名か判定する。"""
    return "_view_" in name and "_initstate_" in name


def base_bddl(path) -> str:
    """仮想 view 名を実在するベース bddl パスへ解決する（非該当はそのまま）。

    パス全体ではなく basename のみを対象に分割する（親ディレクトリに
    '_view_' を含む環境でも壊れないように）。
    """
    p = Path(str(path))
    name = p.name
    if is_virtual_view_name(name):
        name = name.split("_view_")[0] + ".bddl"
        return str(p.with_name(name))
    return str(p)


_IDENTITY_VIEW = re.compile(r"_view_0_0_100_0_0_initstate_\d+(?:_noise_0)?$")


def is_redundant_view_variant(task_name: str) -> bool:
    """恒等視点（shift 無し・scale 100%）かつ観測ノイズ無しの view バリアントか。

    収集・評価ハーネスは set_state_from_flattened でベースの init 状態を
    書き戻すため、initstate_<n> のロボット初期姿勢摂動は実質消える
    （キットの pipeline/rollout.py と同じ挙動）。その結果このバリアントは
    ベースタスクとほぼ同一で、収集するとデータが水増しの重複になる。
    """
    return bool(_IDENTITY_VIEW.search(task_name))


_LANG_RE = re.compile(r"\(:language\s+(.+?)\)\s*\(:", re.S)


def instruction_for(bddl_path) -> str | None:
    """ベース bddl から正規の言語指示を取得する。

    view バリアントの task.language はファイル名を単語連結した壊れた文字列に
    なる（LIBERO-plus grab_language_from_filename）ため、必ずベース bddl の
    (:language ...) を正とする。BDDLUtils があればそれを使い、無ければ正規表現。
    取得できなければ None（呼び出し側で task.language にフォールバック）。
    """
    base = base_bddl(bddl_path)
    try:
        import libero.libero.envs.bddl_utils as BDDLUtils  # 遅延 import（eval venv 前提）

        return str(BDDLUtils.get_problem_info(base)["language_instruction"])
    except Exception:
        pass
    try:
        m = _LANG_RE.search(Path(base).read_text())
        return " ".join(m.group(1).split()) if m else None
    except OSError:
        return None


_FAMILY_RE = re.compile(r"_(view|light|table|add|moved)_")


def family_of(task_name: str) -> str:
    """タスク名から摂動 family を判定する（集計用）。"""
    m = _FAMILY_RE.search(task_name)
    return m.group(1) if m else "plain"
