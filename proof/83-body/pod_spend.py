"""Report the Thrum H3 rentals from controller receipts.

An estimate from the provider timestamps and rate, including transfers and idle
time. This command never contacts the provider and never extends a lease.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import math

BASE=Path(__file__).resolve().parents[2]/".cache/body83"
CAP=3.
ORBIT_CAP=7.  # $10 total, preserving the original $3 allocation separately
FRONT_CAP=1.70  # A sublimit inside the remaining $10. Never add to the total.
# Ephemeral container GB and the rate ceiling used at placement.
CAPTURES=("bones","axis","focus","studio","panel")
SENSORS=("front-fields","front-native","front-response","front-source","front-plain","front-rig","front-urgt","front-mosaic",
         *("front-"+name for name in CAPTURES))
SESSIONS={"h3":("A100 80 GB",160),"turn":("A40 48 GB",180),"orbit":("A40 48 GB",180),
          **{key:("A40 48 GB",180) for key in SENSORS}}
MONTHLY=.10


def load(path):
    return json.loads(path.read_bytes())


def at(stamp):
    value=datetime.fromisoformat(stamp)
    if value.tzinfo is None:
        raise ValueError("Missing UTC offset")
    return value


def estimate(base=BASE):
    items=[]
    sessions = dict(SESSIONS)
    for path in sorted((base / "drive/pods").glob("*/requested.json")):
        sessions[path.parent.relative_to(base).as_posix()] = ("A40 48 GB", 180)
    for folder,(gpu,gb) in sessions.items():
        path=base/folder
        if not (path/"requested.json").exists():
            continue
        if not (path/"pod.json").exists() or not (path/"billing.json").exists():
            raise ValueError(f"{folder} has an unresolved request. Recover by name before running another job.")
        pod=load(path/"pod.json")
        if folder == "front-urgt" or folder.startswith("drive/pods/"):
            gpu = pod.get("gpu",gpu)
        b=load(path/"billing.json")
        if b["name"]!=pod["name"] or load(path/"requested.json")["name"]!=b["name"]:
            raise ValueError("Receipts refer to different pods")
        created=at(b["createdAt"])
        stop=at(b["stopAt"])
        terminated=(path/"deleted.json").is_file()
        if terminated:
            deletion=load(path/"deleted.json")
            if deletion["id"]!=pod["id"]:
                raise ValueError("Deletion is for a different pod")
            checked=at(deletion["verified"])
        elif b.get("checked"):
            checked=at(b["checked"])
        else:
            raise ValueError("No current verification timestamp")
        elapsed=(checked-created).total_seconds()
        if elapsed<0 or not math.isfinite(float(b["cost"])) or float(b["cost"])<=0:
            raise ValueError("Check timestamps and price")
        running=not terminated and b["status"]=="RUNNING"
        rate=float(b["cost"])+gb*MONTHLY/720
        charges=rate*elapsed/3600
        remaining=max(0,(stop-checked).total_seconds()) if running else 0
        items.append(dict(session=folder,gpu=gpu,region=b["dataCenterId"],
            state="DELETED" if terminated else b["status"],checked=checked.isoformat(timespec="seconds"),
            started=created.isoformat(timespec="seconds"),elapsedMinutes=round(elapsed/60,2),
            computeHourly=float(b["cost"]),diskGB=gb,diskHourly=round(rate-float(b["cost"]),6),
            hourly=round(rate,6),estimate=round(charges,5),stopAt=b["stopAt"] if running else None,
            timerMinutes=round(remaining/60,1),untilStop=round(charges+rate*remaining/3600,5)))

    cap=CAP
    for row in items:
        if row["session"].startswith("drive/pods/") and "manualMinutes" in (receipt:=load(base/row["session"]/"pod.json")):
            minutes=receipt["manualMinutes"]
            if (type(minutes) is not int or not 15<=minutes<=120 or
                    load(base/row["session"]/"requested.json").get("manualMinutes")!=minutes):
                raise ValueError("Check manual Studio receipt")
            row["manualMinutes"]=minutes
        elif row["session"]=="orbit":
            cap+=ORBIT_CAP
            row.update(allocationUSD=ORBIT_CAP, availableUSD=round(ORBIT_CAP-row["estimate"],4))
        elif row["session"] in SENSORS or row["session"].startswith("drive/pods/"):
            allowance=FRONT_CAP
            if row["session"].startswith("drive/pods/"):
                allowance=load(base/row["session"]/"pod.json").get("allocationUSD",FRONT_CAP)
                if not 0<allowance<=FRONT_CAP:
                    raise ValueError("Check notebook rental allocation")
            row.update(allocationUSD=allowance, availableUSD=round(allowance-row["estimate"],4))
    return totals(items,cap,closed=bool(items) and all(x["state"]=="DELETED" for x in items))


def totals(items,cap,*,closed):
    agent=[x for x in items if "manualMinutes" not in x]
    total=sum(x["estimate"] for x in agent)
    return dict(pods=items,manualUSD=round(sum(x["estimate"] for x in items if "manualMinutes" in x),4),
                active=sum(x["state"]=="RUNNING" for x in items),capUSD=cap,
                estimateUSD=round(total,4),remainingUSD=round(cap-total,4),
                throughStopsUSD=round(sum(x["untilStop"] for x in agent),4), verifiedClosed=closed)


def display(data):
    print("Thrum H3 only · estimates in USD through the last provider check")
    for p in data["pods"]:
        stamp=p["checked"] if not p["stopAt"] else p["checked"]+" · confirmed stop "+p["stopAt"]
        print(f'{p["gpu"]} · {p["region"]} · {p["state"]} · {p["elapsedMinutes"]:.1f} min '
              f'× ${p["hourly"]:.4f}/h including disk · ${p["estimate"]:.3f} · {stamp}')
        if p.get("allocationUSD"):
            print(f'  Session limit · ${p["availableUSD"]:.3f} left of ${p["allocationUSD"]:.2f}')
    if data.get("manualUSD"):
        print(f'Manual Studio rentals · ${data["manualUSD"]:.3f} outside the agent allowance')
    print(f'${data["estimateUSD"]:.3f} of ${data["capUSD"]:.2f} · ${data["remainingUSD"]:.3f} left · '
          f'${data["throughStopsUSD"]:.3f} projected at current stops')
    if not data["verifiedClosed"]:
        print("Open or unresolved rental. Use h3_session.py status for a fresh read.")
    if data["throughStopsUSD"]>data["capUSD"] or any(
            p.get("allocationUSD",math.inf)<p["untilStop"] for p in data["pods"]):
        print("Projected over budget. End the active rental.")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--json",action="store_true")
    cli.add_argument("--closed",action="store_true",help="Exit 1 unless all known rentals were deleted")
    args=cli.parse_args()
    data=estimate()
    print(json.dumps(data,indent=2)) if args.json else display(data)
    if args.closed and not data["verifiedClosed"]:
        raise SystemExit(1)
