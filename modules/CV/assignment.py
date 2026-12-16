"""Conservative, disjoint instance assignment without spatial cherry-picking.

Only class identity and measured colors bind instances. Relations are evaluated
after assignment, never used to choose whichever boxes satisfy the request.
"""
from __future__ import annotations

from .output import PASS, UNKNOWN, Detection


def assign_instances(objects: list[dict], detections: list[Detection], colors: dict,
                     evidence: dict) -> tuple[dict[int, list[Detection]], dict[int, str]]:
    assigned = {o["id"]: [] for o in objects}
    reasons = {}
    for name in dict.fromkeys(o["name"] for o in objects):
        group = [o for o in objects if o["name"] == name]
        pool = [d for d in detections if d.label == name]
        if len(group) == 1:
            # No competing object identity: retain ALL instances, including extras.
            assigned[group[0]["id"]] = pool
            reasons[group[0]["id"]] = "single requested object group of this class"
            continue

        candidates = {}
        for d in pool:
            passed, unsure, generic = [], [], []
            for obj in group:
                oid, color = obj["id"], colors[obj["id"]]
                if color is None:
                    generic.append(oid)
                else:
                    status = evidence[(d.id, color)].status
                    if status == PASS:
                        passed.append(oid)
                    elif status == UNKNOWN:
                        unsure.append(oid)
            # Explicit color evidence takes priority over an unconstrained group.
            # Conflicting/uncertain color identities remain unresolved.
            candidates[d.id] = passed + unsure if passed else generic + unsure

        for obj in group:
            oid, color = obj["id"], colors[obj["id"]]
            possible = [d for d in pool if oid in candidates[d.id]]
            exclusive = [d for d in possible if candidates[d.id] == [oid]
                         and (color is None or evidence[(d.id, color)].status == PASS)]
            need = obj.get("count")
            if (possible and len(exclusive) == len(possible)
                    and (need is None or len(exclusive) == need)):
                assigned[oid] = exclusive
                reasons[oid] = "exclusive class/color evidence; no detection reused"
            else:
                reasons[oid] = ("identity unresolved: competing same-class objects, uncertain color, "
                                "or insufficient/excess instances")
    return assigned, reasons
