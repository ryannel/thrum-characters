"""A matrix of paired experimental results with explicit gaps and split boundaries."""

from collections import Counter, defaultdict
from inspection.records import ALERT, GAPS, compare, signature, token


def assessment(pairs):
    """Align comparable tests. Never compare the numeric error of one actor
    directly to another's. Keep an individual before/after test in each cell.
    """
    header = {}
    cohort = []
    names = set()
    units = {}
    keys = set()
    for study, old, new in pairs:
        token(study)
        result = compare(old, new)
        actor = new["actor"]
        if actor in names:
            raise ValueError("Repeated actor")
        names.add(actor)
        settings = {k: new[k] for k in ("kind", "schema", "rules")}
        if header and header != settings:
            raise ValueError("Different measurement protocols")
        header = settings
        for key in result["rows"]:
            terms = key.split("/")
            if len(terms) != 4:
                raise ValueError("Bad case")
            case = "/".join(terms[:2])
            for doc in (old, new):
                if key not in doc["rows"]:
                    continue
                if case not in doc["cases"]:
                    raise ValueError("Unknown observation")
                r = doc["rows"][key]
                unit = r["unit"], r["tolerance"]
                if key in units and units[key] != unit:
                    raise ValueError("Incompatible units or tolerance")
                units[key] = unit
            keys.add(key)
        cohort.append((study, old, new, result))
    if not keys:
        raise ValueError("Empty cohort")
    ledger = {}
    groups = defaultdict(Counter)
    repeated = defaultdict(list)
    for study, old, new, result in cohort:
        actor = new["actor"]
        ledger[actor] = dict(
            study=study,
            split=new["split"],
            before=old["stage"],
            after=new["stage"],
            baseline=signature(old),
            candidate=signature(new),
            rejected={
                k: z["rejected"] for k, z in new["cases"].items() if z.get("rejected")
            },
        )
    rows = {}
    for key in sorted(keys):
        a, b, zone, metric = key.split("/")
        sample = a + "/" + b
        cells = {}
        for study, old, new, result in cohort:
            actor = new["actor"]
            case = new["cases"].get(sample, {})
            current = new["rows"].get(key)
            delta = result["rows"].get(key)
            state = (
                current["status"]
                if current
                else "rejected" if case.get("rejected") else "unavailable"
            )
            change = delta["change"] if delta else "unmeasured"
            role = (
                "fitted"
                if case.get("fitted") is True
                else "excluded" if case.get("fitted") is False else "unspecified"
            )
            reason = case.get("rejected")
            prev = old["rows"].get(key)
            row = dict(
                status=state,
                change=change,
                view_role=role,
                rejection=reason,
                old=prev["error"] if prev else None,
                new=current["error"] if current else None,
                coverage=current["coverage"] if current else 0.0,
            )
            cells[actor] = row
            if delta is None:
                continue
            summary = groups[(actor, role, metric)]
            summary[change] += 1
            if state in GAPS:
                summary["uncertain"] += 1
            if state in ALERT:
                summary["flags"] += 1
            if change in ("regressed", "lost") or state in ALERT:
                repeated[(actor, a, zone, metric)].append(
                    dict(camera=b, role=role, status=state, change=change)
                )
        rows[key] = dict(unit=units[key][0], budget=units[key][1], cells=cells)
    return dict(
        **header,
        actors=ledger,
        rows=rows,
        groups=[
            dict(actor=k[0], view_role=k[1], metric=k[2], counts=dict(v))
            for k, v in sorted(groups.items())
        ],
        repeated=[
            dict(actor=k[0], action=k[1], zone=k[2], metric=k[3], views=v)
            for k, v in sorted(repeated.items())
            if len(v) > 1
        ],
        regression=any(q.get("regressed") or q.get("lost") for q in groups.values())
    )
