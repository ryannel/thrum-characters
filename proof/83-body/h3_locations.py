"""Inspect worldwide RunPod availability without creating a pod or exposing art.

By default print the local weights budget. --live makes GET requests only.
--save retains a small, anonymous quote for --replay on an offline machine.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path

from h3 import LOCK
from h3_session import DC, DISK, GPU, HOURS, LIMIT, MONTHLY, api

MIN_VRAM = 48
STOCK = ("HIGH", "MEDIUM", "LOW")
CATALOG = "catalog/datacenters?include=GPU_AVAILABILITY"


def storage():
    total = sum(v["size"] for v in LOCK["files"].values())
    return dict(modelBytes=total, files=len(LOCK["files"]), accountFreeGB=100,
                extraPerGBMonthUSD=.09, writePer1000USD=.005, readPer1000USD=.0005)


def rate(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(value) and value >= 0 else None


def offers(gpus, sites, *, minimum=MIN_VRAM):
    """Include alternatives for comparison. Missing data is never free capacity."""
    secure = {g["id"]: g for g in gpus if g.get("secure") is True
              and (rate(g.get("memory")) or 0) >= minimum
              and g.get("manufacturer") == "NVIDIA"}
    rows = []
    for site in sites:
        disk = rate((site.get("podDiskPrice") or {}).get("containerDiskPerGbMonth"))
        if disk is None:
            continue
        for match in site.get("gpuAvailability") or ():
            gpu = secure.get(match.get("id"))
            if not gpu or match.get("availability") not in STOCK:
                continue
            price = rate((gpu.get("price") or {}).get("secure"))
            if not price:
                continue
            hourly = price + DISK * disk / 720
            rows.append(dict(site=site["id"], region=site.get("region", "?"),
                             gpu=gpu["id"], vramGB=gpu["memory"], stock=match["availability"],
                             gpuUSD=price, diskGBMonthUSD=disk, hourlyUSD=round(hourly, 6),
                             stopUSD=round(HOURS * hourly, 6),
                             currentPlan=site["id"] == DC and gpu["id"] == GPU
                             and price <= LIMIT and disk <= MONTHLY))
    return sorted(rows, key=lambda x: (x["hourlyUSD"], STOCK.index(x["stock"]), x["site"], x["gpu"]))


def quote():
    if os.getenv("THRUM_OFFLINE"):
        raise RuntimeError("Offline. Use --replay for a saved quote.")
    gpu = api("GET", "catalog/gpus")["gpus"]
    sites = api("GET", CATALOG)["dataCenters"]
    volumes = api("GET", "global-volumes")
    # Keep neither storage names nor identifiers. Another page means at least this many.
    return dict(at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                diskGB=DISK, stopHours=HOURS, storage=storage(),
                globalVolumesSeen=len(volumes["globalVolumes"]), sites=len(sites),
                offers=offers(gpu, sites))


def show(result, include_all=False):
    data = result["storage"]
    print(f'{data["files"]} pinned files, {data["modelBytes"]/1e9:.2f} GB. '
          f'{data["accountFreeGB"]} GB included across the account. Requests cost extra.')
    if "at" not in result:
        return
    print(f'{result["at"]} · {result["sites"]} sites checked · {result["globalVolumesSeen"]} '
          f'global volumes seen · Secure with {result["diskGB"]} GB temporary disk')
    print(f'USD/h   {result["stopHours"]}h USD  Stock    Site          GPU')
    for item in result["offers"]:
        if include_all or item["gpu"] == GPU:
            print(f'{item["hourlyUSD"]:6.4f}  {item["stopUSD"]:6.4f}  {item["stock"]:7s}  '
                  f'{item["site"]:12s}  {item["gpu"]}', "*" if item["currentPlan"] else "")
    if not any(row["gpu"] == GPU for row in result["offers"]):
        print(f"No {GPU} with quoted stock.")
    print("* matches the current controller. A quote never reserves a GPU or authorises a transfer.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--live", action="store_true")
    source.add_argument("--replay", type=Path)
    parser.add_argument("--save", type=Path, help="New file for --live only")
    parser.add_argument("--all", action="store_true", help="Show other Secure NVIDIA GPUs with at least 48 GB")
    args = parser.parse_args()
    if args.save and not args.live:
        parser.error("--save requires --live")
    result = quote() if args.live else (json.loads(args.replay.read_bytes()) if args.replay else dict(storage=storage()))
    if args.save:
        with args.save.open("x") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    show(result, args.all)


if __name__ == "__main__":
    main()
