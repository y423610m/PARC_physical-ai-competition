"""人手キュレーションの指示文パラフレーズバンク。

機械的な単語置換ではなく、タスクの指示パターンごとに自然な言い換え文を
約 10 通りずつ用意し、スロット（対象物・目的地）を保って埋め込む。
エピソード単位で決定的にサンプルする。
"""

from __future__ import annotations

import hashlib
import random
import re

# (パターン, テンプレート群)。{o}=対象物, {t}=目的地, {p}=前置詞(on/in), {pt}=onto/into
_BANK: list[tuple[re.Pattern, list[str]]] = [
    (
        re.compile(r"^pick (?:up )?the (?P<o>.+?) and place it (?P<p>on|in) the (?P<t>.+)$"),
        [
            "pick up the {o} and place it {p} the {t}",
            "grab the {o} and put it {p} the {t}",
            "take the {o} and set it down {p} the {t}",
            "lift the {o} and place it {p} the {t}",
            "pick the {o} up and move it {pt} the {t}",
            "move the {o} {pt} the {t}",
            "put the {o} {pt} the {t}",
            "carefully pick up the {o} and place it {p} the {t}",
            "pick up the {o}, then place it {p} the {t}",
            "grab the {o} and drop it {p} the {t}",
        ],
    ),
    (
        re.compile(r"^put the (?P<o>.+?) (?P<p>on|in) the (?P<t>.+)$"),
        [
            "put the {o} {p} the {t}",
            "place the {o} {p} the {t}",
            "set the {o} {p} the {t}",
            "move the {o} {pt} the {t}",
            "pick up the {o} and place it {p} the {t}",
            "grab the {o} and put it {p} the {t}",
            "position the {o} {p} the {t}",
            "take the {o} and set it {p} the {t}",
            "put the {o} down {p} the {t}",
            "transfer the {o} {pt} the {t}",
        ],
    ),
    (
        re.compile(r"^put the (?P<o>.+?) on top of the (?P<t>.+)$"),
        [
            "put the {o} on top of the {t}",
            "place the {o} on top of the {t}",
            "set the {o} on the {t}",
            "move the {o} onto the {t}",
            "pick up the {o} and place it on top of the {t}",
            "grab the {o} and put it on the {t}",
            "stack the {o} on top of the {t}",
            "lift the {o} onto the {t}",
            "take the {o} and set it on the {t}",
            "position the {o} on top of the {t}",
        ],
    ),
    (
        re.compile(r"^open the (?P<t>.+)$"),
        [
            "open the {t}",
            "pull open the {t}",
            "slide open the {t}",
            "open up the {t}",
            "please open the {t}",
            "pull the {t} open",
            "gently open the {t}",
            "grab and open the {t}",
            "open the {t} fully",
            "reach over and open the {t}",
        ],
    ),
    (
        re.compile(r"^close the (?P<t>.+)$"),
        [
            "close the {t}",
            "push the {t} closed",
            "slide the {t} shut",
            "shut the {t}",
            "please close the {t}",
            "push closed the {t}",
            "gently close the {t}",
            "close the {t} completely",
            "push the {t} shut",
            "reach over and close the {t}",
        ],
    ),
    (
        re.compile(r"^turn on the (?P<t>.+)$"),
        [
            "turn on the {t}",
            "switch on the {t}",
            "power on the {t}",
            "turn the {t} on",
            "flip on the {t}",
            "please turn on the {t}",
            "activate the {t}",
            "switch the {t} on",
            "reach over and turn on the {t}",
            "press the knob to turn on the {t}",
        ],
    ),
    (
        re.compile(r"^push the (?P<o>.+?) to the (?P<t>.+)$"),
        [
            "push the {o} to the {t}",
            "slide the {o} to the {t}",
            "move the {o} toward the {t}",
            "push the {o} over to the {t}",
            "slide the {o} across to the {t}",
            "nudge the {o} to the {t}",
            "please push the {o} to the {t}",
            "push the {o} until it reaches the {t}",
            "shift the {o} to the {t}",
            "move the {o} over to the {t}",
        ],
    ),
]

_PT = {"on": "onto", "in": "into"}


def rephrase(instruction: str, seed_key: str, p: float = 0.5) -> str:
    """確率 p でバンクから自然な言い換えを選ぶ（seed_key ごとに決定的）。

    どのパターンにも一致しない指示はそのまま返す（安全側）。
    """
    if p <= 0:
        return instruction
    text = instruction.strip().lower()
    rng = random.Random(hashlib.sha256(seed_key.encode()).hexdigest())
    if rng.random() >= p:
        return instruction
    for pattern, templates in _BANK:
        m = pattern.match(text)
        if not m:
            continue
        slots = m.groupdict()
        if "p" in slots:
            slots["pt"] = _PT.get(slots["p"], slots["p"])
        return rng.choice(templates).format(**slots)
    return instruction
