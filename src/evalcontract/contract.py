"""Evaluation contract: declares the structure a valid split must respect."""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Contract:
    """Declares which columns define groups, time order, and nuisance factors."""

    groups: str
    order: str | None = None
    factors: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not self.groups:
            raise ValueError("a contract must name a group column")
