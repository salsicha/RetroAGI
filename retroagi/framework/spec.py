"""Pure-Python ChoiceSpec & outcome prediction metadata (zero PyTorch, zero
domain imports). Re-exported by ``outcome_network.py`` for backwards compatibility."""

from dataclasses import dataclass
from typing import Optional

PREDICTIONS = (
    "death",
    "infeasible",
    "finished",
    "stuck",
    "progress",
    "frames",
    "points",
    "reach",
    "lost",
)
CHANCES, AMOUNTS = (0, 1, 2, 3, 7), (4, 5, 6, 8)
AFTER = PREDICTIONS.index("lost")
SCALES = (64.0, 64.0, 5.0, 512.0)
FIRST_PREDICTIONS = 7


@dataclass(frozen=True)
class TokenGroup:
    """One group of the state's tokens: ``slots`` tokens of ``width``
    numbers (slots 0: the agent's own single token), each with ``heads``
    choices about it. ``scale``: what each number is divided by to bring it
    to about one. ``present``: the (first, last) columns that are all zero
    in an unused slot (None: never unused)."""

    name: str
    slots: int
    width: int
    heads: int
    scale: tuple
    present: Optional[tuple] = None


@dataclass(frozen=True)
class Kind:
    """One kind of choice: about the things of token group ``group`` (an
    index), its variants (``modifiers`` of them) on that group's heads from
    ``first`` on."""

    name: str
    group: int
    first: int
    modifiers: int


@dataclass(frozen=True)
class ChoiceSpec:
    groups: tuple
    kinds: tuple

    @staticmethod
    def from_plain(plain: dict) -> "ChoiceSpec":
        groups = tuple(
            TokenGroup(
                **{
                    **g,
                    "scale": tuple(g["scale"]),
                    "present": tuple(g["present"]) if g["present"] else None,
                }
            )
            for g in plain["groups"]
        )
        return ChoiceSpec(groups, tuple(Kind(**k) for k in plain["kinds"]))

    def kind_names(self) -> tuple:
        return tuple(k.name for k in self.kinds)
