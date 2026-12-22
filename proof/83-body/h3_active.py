"""Read the status of Thrum's known pods. Never rent, renew, stop or adopt one."""
from datetime import datetime, timezone
import math
import os
import re
from pathlib import Path

import pod_spend as costs

JOBS = {
    "h3":"H3 front",
    "turn":"H3 turn studies",
    "orbit":"H3 rotation",
    "front-urgt":"Depth and normals · URGT",
    "front-fields":"Depth and normals",
    "front-native":"Full-frame maps",
    "front-response":"Geometry checks",
}


def describe(row, base):
    session = row["session"]
    path = base / session
    if not path.resolve().is_relative_to(base.resolve()) or path.is_symlink():
        raise ValueError("Check rental folder")
    record = costs.load(path / "pod.json")
    if not re.fullmatch(r"[a-zA-Z0-9._-]{1,120}",record["name"]):
        raise ValueError("Check pod name")
    notebook = session.startswith("drive/pods/")
    job = "Orla notebook" if notebook else JOBS.get(session, "Orla reference study")
    return dict(row, name=record["name"], notebook=notebook, job=job)


def _refresh(row, base):
    """GET just this registered pod. No raw provider data is returned or saved."""
    from h3_pod import api
    record = costs.load(base/row["session"]/"pod.json")
    key = record["id"]
    if (not re.fullmatch(r"[a-zA-Z0-9-]{1,80}",key) or record["name"]!=row["name"]):
        raise ValueError("Check rental identity")
    data = api("GET", "pods/"+key)
    if data is None:
        return dict(row, state="MISSING", live=True, warning="Missing at RunPod. Verify closure with the original controller.")
    if (data["name"]!=row["name"] or data["id"]!=key or data["dataCenterId"]!=row["region"]
            or data["gpu"]["count"]!=1 or data["cloud"]!="SECURE"):
        raise ValueError("Changed rental identity")
    rate = float(data["cost"])
    if rate!=row["computeHourly"] or not math.isfinite(rate):
        raise ValueError("Changed pricing")
    status = data["status"]
    if not re.fullmatch(r"[A-Z_]{1,40}",status):
        raise ValueError("Unknown provider status")
    stamp = datetime.now(timezone.utc)
    start = costs.at(data["createdAt"])
    if abs((start-costs.at(row["started"])).total_seconds())>=1 or start > stamp:
        raise ValueError("Check rental timing")
    end = costs.at(data["stopAt"]) if data.get("stopAt") else None
    if status!="RUNNING":
        return dict(row,state=status,stopAt=None,checked=stamp.isoformat(timespec="seconds"),live=True,
                    timerMinutes=0,warning="Check storage and close the original rental.")
    delta = (stamp-start).total_seconds()
    amount = row["hourly"] * delta / 3600
    mins = max(0,(end-stamp).total_seconds()/60) if end else 0
    return dict(row, state=status, live=True, checked=stamp.isoformat(timespec="seconds"),
                elapsedMinutes=round(delta/60,2), estimate=round(amount,5), stopAt=data.get("stopAt"),
                timerMinutes=round(mins,1), untilStop=round(amount+row["hourly"]*mins/60,5),
                warning="" if end else "No timed stop reported. Check RunPod now.")


def snapshot(base=costs.BASE, live=False):
    """Keep admission decisions on the original receipts. Enrich for display only."""
    base=Path(base)
    if live and os.getenv("THRUM_OFFLINE"):
        raise ValueError("Live status requires an online notebook.")
    try:
        ledger=costs.estimate(base)
        closed=[r for r in ledger["pods"] if r["state"]=="DELETED"]
        last=max(closed,key=lambda r:costs.at(r["checked"]),default=None)
        latest=describe(last,base) if last else None
        rows=[]
        for item in ledger["pods"]:
            if item["state"]=="DELETED":
                continue
            row=dict(describe(item,base), warning="", live=False)
            if live:
                try:
                    row=_refresh(row,base)
                except Exception:
                    # API errors can include credentials or provider response bodies.
                    row["warning"]="Couldn’t verify this pod. Showing its last saved status."
            stamp=datetime.now(timezone.utc)
            row["ageSeconds"]=max(0,int((stamp-costs.at(row["checked"])).total_seconds()))
            row["expired"]=bool(row["stopAt"] and costs.at(row["stopAt"])<=stamp)
            if row["expired"] and not row["warning"]:
                row["warning"]="Stop time passed. Verify the pod in RunPod before renting again."
            if "allocationUSD" in row:
                row["availableUSD"]=round(row["allocationUSD"]-row["estimate"],4)
            rows.append(row)
        if live and rows:
            # Use the same timestamp for the header and the per-pod balance.
            # Keep closure and admission tied to the original receipts.
            latest_rows = {r["session"]:r for r in rows}
            pods = [latest_rows.get(r["session"],r) for r in ledger["pods"]]
            total = sum(r["estimate"] for r in pods)
            ledger.update(pods=pods,active=sum(r["state"]=="RUNNING" for r in rows),
                          estimateUSD=round(total,4),remainingUSD=round(ledger["capUSD"]-total,4),
                          throughStopsUSD=round(sum(r["untilStop"] for r in pods),4))
        return dict(ledger,open=rows,latest=latest)
    except (OSError, KeyError, TypeError) as err:
        raise ValueError("Check local RunPod receipts before starting another job.") from err
