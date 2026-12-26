from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from nurse_rostering.evaluator import OFF_SHIFT, ScheduleInput, validate_schedule
from nurse_rostering.instance import NurseRosteringInstance

Cell = tuple[str, int]


def region(inst: NurseRosteringInstance, *, nurses: Iterable[str] | None = None,
           days: Iterable[int] | None = None) -> frozenset[Cell]:
    """Cartesian nurse/day region; explicit cell sets also support arbitrary blocks."""
    selected_nurses = tuple(inst.nurse_ids if nurses is None else nurses)
    selected_days = tuple(range(inst.horizon) if days is None else days)
    if any(n not in inst.nurse_ids for n in selected_nurses):
        raise ValueError("region contains an unknown nurse")
    if any(type(d) is not int or not 0 <= d < inst.horizon for d in selected_days):
        raise ValueError("region contains an invalid day")
    return frozenset((n, d) for n in selected_nurses for d in selected_days)


@dataclass(frozen=True)
class WorkOffView:
    """Identity-safe structural view. Shift labels must be supplied on reconstruction.

    This intentionally cannot invent E/D/L assignments from booleans. Retaining the
    original roster as the assignment input gives a lossless round trip.
    """

    nurse_ids: tuple[str, ...]
    work: tuple[tuple[bool, ...], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "nurse_ids", tuple(self.nurse_ids))
        object.__setattr__(self, "work", tuple(tuple(row) for row in self.work))

    @classmethod
    def from_roster(cls, schedule: ScheduleInput, inst: NurseRosteringInstance) -> WorkOffView:
        rows = validate_schedule(schedule, inst)
        return cls(tuple(inst.nurse_ids), tuple(tuple(s != OFF_SHIFT for s in row) for row in rows))

    def validate(self, inst: NurseRosteringInstance) -> None:
        if self.nurse_ids != tuple(inst.nurse_ids) or len(self.work) != len(inst.nurse_ids):
            raise ValueError("Work/Off nurse ordering does not match the instance")
        if any(len(row) != inst.horizon or any(type(v) is not bool for v in row) for row in self.work):
            raise ValueError("Work/Off view must contain horizon-length boolean rows")

    def locks(self, inst: NurseRosteringInstance) -> dict[Cell, bool]:
        self.validate(inst)
        return {(n, d): self.work[i][d] for i, n in enumerate(self.nurse_ids) for d in range(inst.horizon)}

    def assign(self, shifts: ScheduleInput, inst: NurseRosteringInstance) -> list[list[str]]:
        """Apply working shift choices, clearing Off positions; never guess a shift."""
        self.validate(inst)
        rows = validate_schedule(shifts, inst)
        for i, row in enumerate(rows):
            for d, working in enumerate(self.work[i]):
                if working and row[d] == OFF_SHIFT:
                    raise ValueError(f"Work position {self.nurse_ids[i]}/{d} needs a working shift")
                if not working:
                    row[d] = OFF_SHIFT
        return rows
