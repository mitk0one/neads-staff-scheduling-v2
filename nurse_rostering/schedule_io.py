"""Reading and writing of schedules (JSON) and a stable schedule fingerprint."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

from .instance import NurseRosteringInstance


def _instance_payload(inst: NurseRosteringInstance) -> dict:
    return {
        "horizon": int(inst.horizon),
        "nurse_ids": list(inst.nurse_ids),
        "shifts": {
            sid: {"length": int(s.length), "forbidden_next": list(s.forbidden_next)}
            for sid, s in sorted(inst.shifts.items())
        },
        "staff": {
            nid: {
                "max_shifts": dict(sorted(m.max_shifts.items())),
                "min_total_minutes": m.min_total_minutes,
                "max_total_minutes": m.max_total_minutes,
                "min_consec_shifts": m.min_consec_shifts,
                "max_consec_shifts": m.max_consec_shifts,
                "min_consec_days_off": m.min_consec_days_off,
                "max_weekends": m.max_weekends,
                "fairness_threshold": m.fairness_threshold,
            }
            for nid, m in sorted(inst.staff.items())
        },
        "days_off": {n: sorted(int(d) for d in days) for n, days in sorted(inst.days_off.items())},
        "shift_on_requests": [[r.nurse, int(r.day), r.shift, int(r.weight)] for r in inst.shift_on_requests],
        "shift_off_requests": [[r.nurse, int(r.day), r.shift, int(r.weight)] for r in inst.shift_off_requests],
        "cover": [
            [int(day), sid, int(q.required), int(q.under_penalty), int(q.over_penalty)]
            for (day, sid), q in sorted(inst.cover.items())
        ],
    }


def _sha256(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def instance_fingerprint(inst: NurseRosteringInstance) -> str:
    return _sha256(_instance_payload(inst))


def schedule_fingerprint(schedule: Sequence[Sequence[str]], inst: NurseRosteringInstance) -> str:
    """The same schedule on the same instance always gives the same fingerprint."""
    mapping = {n: list(row) for n, row in zip(inst.nurse_ids, schedule)}
    return _sha256({"instance": instance_fingerprint(inst), "schedule": mapping})


def load_schedule(path: str | Path, inst: NurseRosteringInstance) -> list[list[str]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    mapping = document["schedule"]
    missing = set(inst.nurse_ids) ^ set(mapping)
    if missing:
        raise ValueError(f"{path}: the nurse identifiers do not match the instance: {sorted(missing)}")
    return [list(mapping[nurse]) for nurse in inst.nurse_ids]


def schedule_lines(schedule: Sequence[Sequence[str]], inst: NurseRosteringInstance) -> str:
    """A compact JSON object with one nurse per line."""
    rows = [f'    "{n}": {json.dumps(list(r))}' for n, r in zip(inst.nurse_ids, schedule)]
    return "{\n" + ",\n".join(rows) + "\n  }"


def save_schedule(path: str | Path, schedule: Sequence[Sequence[str]],
                  inst: NurseRosteringInstance, **details) -> None:
    head = "".join(f"  {json.dumps(k)}: {json.dumps(v, ensure_ascii=False)},\n" for k, v in details.items())
    text = "{\n" + head + '  "schedule": ' + schedule_lines(schedule, inst) + "\n}\n"
    Path(path).write_text(text, encoding="utf-8", newline="\n")
