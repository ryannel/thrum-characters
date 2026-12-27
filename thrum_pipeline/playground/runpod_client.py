"""Full RunPod REST v2 client + MiniMax H3 pod provisioner, SSH tunnel manager, and spend/quota monitor.

All credentials stay strictly on the local controller (`.env`). Zero keys are ever copied to a pod.
Every pod launch includes a server-side `stopAt` safety lease so an idle or forgotten pod cannot
bleed account credits.
"""

from __future__ import annotations

import ipaddress
import json
import os
import secrets
import shutil
import socket
import subprocess as sp
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import requests

from ..contract import ROOT

RUNPOD_V2_BASE = "https://api.runpod.io/v2"
H3_LOCK_PATH = ROOT / "proof" / "83-body" / "h3-models.json"
RUNPOD_STATE_DIR = ROOT / "workspace" / "playground" / "_runpod"
DEFAULT_H3_IMAGE = "runpod/pytorch:1.2.0-cu1281-torch291-ubuntu2404"
DEFAULT_DISK_GB = 180
DISK_RATE_PER_GB_MONTH = 0.10
DEFAULT_TUNNEL_PORT = 18188

# Recommended H3-capable GPUs (>= 48 GB VRAM for INT8 DiT + Qwen3-VL 32B INT8 + FP16 VAE)
RECOMMENDED_H3_GPUS: list[dict[str, Any]] = [
    {
        "id": "NVIDIA A40",
        "label": "NVIDIA A40 (48 GB)",
        "tier": "Recommended · Best Value",
        "min_vram_gb": 48,
        "recommended_dcs": ["CA-MTL-1", "CA-MTL-3", "EU-RO-1"],
        "notes": "Thrum's proven cost baseline (~$0.59/hr + disk). Runs 7.5 MP 10-view turnarounds smoothly.",
    },
    {
        "id": "NVIDIA L40S",
        "label": "NVIDIA L40S (48 GB)",
        "tier": "Fast 48 GB",
        "min_vram_gb": 48,
        "recommended_dcs": ["CA-MTL-1", "CA-MTL-3", "US-KS-2"],
        "notes": "Faster Ada 48 GB compute for interactive Draft/Confirm rolling.",
    },
    {
        "id": "NVIDIA A100 80GB PCIe",
        "label": "NVIDIA A100 80GB PCIe",
        "tier": "High-Res 80 GB",
        "min_vram_gb": 80,
        "recommended_dcs": ["CA-MTL-3", "CA-MTL-1", "US-TX-3"],
        "notes": "80 GB VRAM headroom for ultra-high-res 20–47 MP renders.",
    },
    {
        "id": "NVIDIA H100 80GB HBM3",
        "label": "NVIDIA H100 80GB HBM3",
        "tier": "Fastest 80 GB",
        "min_vram_gb": 80,
        "recommended_dcs": ["CA-MTL-1", "CA-MTL-3", "US-KS-2"],
        "notes": "Top speed for rapid multi-roll sessions + full 10-view bursts.",
    },
    {
        "id": "NVIDIA H200",
        "label": "NVIDIA H200 (141 GB)",
        "tier": "Ultra 141 GB",
        "min_vram_gb": 141,
        "recommended_dcs": ["CA-MTL-4", "CA-MTL-3"],
        "notes": "Maximum VRAM & speed when available.",
    },
]

# Self-contained remote bootstrap script uploaded to `/root/thrum_h3/bootstrap_h3.py`
REMOTE_BOOTSTRAP_SCRIPT = r'''"""Remote MiniMax-H3-Image ComfyUI bootstrapper for Thrum Character Playground."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time
from urllib.request import urlopen

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
HERE = Path("/root/thrum_h3")
COMFY = HERE / "ComfyUI"
LOCK = json.loads((HERE / "h3-models.json").read_bytes())
SERVER = "http://127.0.0.1:8188"
COMFY_TGZ_SHA = "3b1c1e5d05fe2eecd38e9b9e1d02c1a886f16f25e0be17856b9699eb696bf1bf"


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args, **kw):
    sp.run(args, check=True, **kw)


def fetch(relpath: str) -> None:
    spec = LOCK["files"][relpath]
    dest = COMFY / "models" / relpath
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        url = f'https://huggingface.co/{LOCK["repo"]}/resolve/{LOCK["revision"]}/{relpath}'
        tmp = dest.with_suffix(".part")
        print(f"[download] {relpath} ({spec['size'] / 1e9:.2f} GB)...", flush=True)
        run("curl", "--fail", "--silent", "--show-error", "--location", "--proto", "=https",
            "--connect-timeout", "30", "--max-time", "1500", "--output", str(tmp), url)
        if tmp.stat().st_size != spec["size"] or digest(tmp) != spec["sha256"]:
            raise ValueError(f"Checksum mismatch on {relpath}")
        tmp.replace(dest)
    elif digest(dest) != spec["sha256"]:
        raise ValueError(f"Existing file checksum mismatch on {relpath}")
    print(f"[verified] {relpath}", flush=True)


def comfy_ready() -> bool:
    try:
        with urlopen(SERVER + "/object_info/MiniMaxH3ImageConditioning", timeout=4) as resp:
            return b"MiniMaxH3ImageConditioning" in resp.read()
    except OSError:
        return False


def main() -> None:
    t0 = time.monotonic()
    if comfy_ready():
        print("H3_COMFY_READY (already running)", flush=True)
        return

    import torch
    assert torch.cuda.is_available(), "CUDA unavailable on pod"
    print(f"[gpu] {torch.cuda.get_device_name()} | PyTorch {torch.__version__}", flush=True)

    # 1. Fetch pinned ComfyUI
    if not (COMFY / "main.py").exists():
        print("[comfyui] Downloading pinned ComfyUI...", flush=True)
        url = "https://codeload.github.com/Comfy-Org/ComfyUI/tar.gz/" + LOCK["comfyui"]
        tgz = HERE / "comfy.tgz"
        run("curl", "-fsSL", "--proto", "=https", url, "-o", str(tgz))
        if digest(tgz) != COMFY_TGZ_SHA:
            raise ValueError("ComfyUI tarball hash mismatch")
        COMFY.mkdir(parents=True, exist_ok=True)
        run("tar", "-xzf", str(tgz), "-C", str(COMFY), "--strip-components=1")
    print(f"[comfyui] Ready in {time.monotonic()-t0:.1f}s", flush=True)

    # 2. Parallel download of pinned H3 weights + pip requirements
    with ThreadPoolExecutor(3) as pool:
        futures = [pool.submit(fetch, p) for p in LOCK["files"]]
        print("[deps] Installing ComfyUI Python dependencies...", flush=True)
        run(sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q",
            "-r", str(COMFY / "requirements.txt"))
        for f in futures:
            f.result()
    print(f"[weights] All 3 MiniMax H3 weights verified in {time.monotonic()-t0:.1f}s", flush=True)

    # 3. Launch loopback ComfyUI (accessible locally on pod & via controller SSH tunnel)
    if not comfy_ready():
        print("[comfyui] Starting loopback ComfyUI server on 127.0.0.1:8188...", flush=True)
        logf = (HERE / "comfy.log").open("w")
        sp.Popen(
            [sys.executable, "-u", "main.py", "--listen", "127.0.0.1", "--port", "8188",
             "--disable-all-custom-nodes", "--disable-metadata"],
            cwd=COMFY, stdout=logf, stderr=sp.STDOUT, start_new_session=True,
        )
        for _ in range(120):
            if comfy_ready():
                print(f"H3_COMFY_READY in {time.monotonic()-t0:.1f}s", flush=True)
                return
            time.sleep(2)
        raise RuntimeError("Timed out waiting for ComfyUI MiniMaxH3ImageConditioning node")


if __name__ == "__main__":
    main()
'''


def load_env_secret(name: str) -> str:
    val = os.getenv(name, "").strip()
    if val:
        return val
    env_path = ROOT / ".env"
    if env_path.is_file():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if s.startswith(f"{name}="):
                return s.split("=", 1)[1].strip().strip("\"'")
    return ""


def has_runpod_key() -> bool:
    return bool(load_env_secret("RUNPOD_API_KEY"))


def _require_online_key() -> str:
    if os.getenv("THRUM_OFFLINE") == "1":
        raise RuntimeError("RunPod calls are disabled while THRUM_OFFLINE=1.")
    tok = load_env_secret("RUNPOD_API_KEY")
    if not tok:
        raise RuntimeError("RUNPOD_API_KEY is not set in environment or .env.")
    return tok


def _rp_request(method: str, path: str, *, body: dict[str, Any] | None = None, timeout: tuple[int, int] = (10, 35)) -> Any:
    token = _require_online_key()
    url = f"{RUNPOD_V2_BASE}/{path.lstrip('/')}"
    r = requests.request(
        method,
        url,
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        json=body,
        timeout=timeout,
        allow_redirects=False,
    )
    if r.status_code == 404 and method == "GET" and path.startswith("pods/"):
        return None
    if not r.ok:
        detail = r.text[:320].replace(token, "[redacted]")
        raise RuntimeError(f"RunPod {method} /{path} HTTP {r.status_code}: {detail}")
    if r.status_code == 204 or not r.content:
        return {}
    return r.json()


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None


def _summarize_pod(p: dict[str, Any], now_dt: datetime) -> dict[str, Any]:
    pid = p.get("id", "")
    status = str(p.get("status") or "UNKNOWN").upper()
    gpu_obj = p.get("gpu") if isinstance(p.get("gpu"), dict) else {}
    gpu_id = gpu_obj.get("id") or str(p.get("gpu") or "GPU")
    gpu_mem = gpu_obj.get("memory")
    gpu_count = int(gpu_obj.get("count") or 1)
    cost_hr = float(p.get("cost") or 0.0)
    disk_gb = float(p.get("disk") or 0.0)
    disk_hr = round(disk_gb * DISK_RATE_PER_GB_MONTH / 720.0, 4)
    total_hr = round((cost_hr if status == "RUNNING" else 0.0) + disk_hr, 4)

    started = _parse_iso(p.get("startedAt") or p.get("createdAt"))
    stop_at = _parse_iso(p.get("stopAt"))
    elapsed_min = 0.0
    if started and status == "RUNNING":
        elapsed_min = max(0.0, (now_dt - started).total_seconds() / 60.0)
    est_session_usd = round((cost_hr + disk_hr) * (elapsed_min / 60.0), 4) if status == "RUNNING" else 0.0
    remaining_min = None
    if stop_at and status == "RUNNING":
        remaining_min = round(max(0.0, (stop_at - now_dt).total_seconds() / 60.0), 1)

    ssh_direct = (p.get("ssh") or {}).get("direct")
    ssh_ready = bool(ssh_direct and ssh_direct.get("host") and ssh_direct.get("port"))
    return {
        "id": pid,
        "name": p.get("name", pid),
        "status": status,
        "actions": list(p.get("actions") or []),
        "gpu": gpu_id,
        "gpu_count": gpu_count,
        "gpu_memory_gb": gpu_mem,
        "datacenter": p.get("dataCenterId") or "",
        "cloud": p.get("cloud") or "SECURE",
        "disk_gb": int(disk_gb),
        "cost_per_hr": round(cost_hr, 4),
        "disk_per_hr": disk_hr,
        "total_per_hr": total_hr,
        "elapsed_min": round(elapsed_min, 1),
        "est_session_usd": est_session_usd,
        "created_at": p.get("createdAt"),
        "started_at": p.get("startedAt"),
        "stop_at": p.get("stopAt"),
        "remaining_min": remaining_min,
        "ssh_ready": ssh_ready,
        "ssh_direct": ssh_direct,
        "comfy_proxy_url": f"https://{pid}-8188.proxy.runpod.net" if pid else "",
    }


def get_runpod_overview() -> dict[str, Any]:
    """Fetch live account balance, spend limits/quota, 30d/today billing, pods, and active tunnel status."""
    configured = has_runpod_key()
    if os.getenv("THRUM_OFFLINE") == "1":
        return {
            "online": False,
            "configured": configured,
            "note": "Offline mode (THRUM_OFFLINE=1)",
            "balance_usd": None,
            "billing_mode": None,
            "spend_rate": {"current": 0.0, "limit": None},
            "spend_today_usd": 0.0,
            "spend_30d_usd": 0.0,
            "pods": [],
            "tunnel": TUNNEL_MANAGER.status(),
            "bootstrap": BOOTSTRAP_STATE.snapshot(),
        }
    if not configured:
        return {
            "online": False,
            "configured": False,
            "note": "Set RUNPOD_API_KEY in .env to enable RunPod GPU control.",
            "balance_usd": None,
            "billing_mode": None,
            "spend_rate": {"current": 0.0, "limit": None},
            "spend_today_usd": 0.0,
            "spend_30d_usd": 0.0,
            "pods": [],
            "tunnel": TUNNEL_MANAGER.status(),
            "bootstrap": BOOTSTRAP_STATE.snapshot(),
        }

    now_dt = datetime.now(timezone.utc)
    errors: list[str] = []

    balance_usd = None
    billing_mode = None
    try:
        bal = _rp_request("GET", "billing/balance")
        balance_usd = round(float(bal.get("balanceAmount", 0.0)), 2)
        billing_mode = bal.get("billingMode")
    except Exception as exc:
        errors.append(f"balance: {exc}")

    spend_rate = {"current": 0.0, "limit": None}
    serverless_limit = None
    try:
        lim = _rp_request("GET", "account/limits")
        sr = lim.get("spendRate") or {}
        spend_rate = {
            "current": round(float(sr.get("current", 0.0)), 4),
            "limit": float(sr["limit"]) if sr.get("limit") is not None else None,
        }
        serverless_limit = (lim.get("serverlessWorkers") or {}).get("limit")
    except Exception as exc:
        errors.append(f"limits: {exc}")

    spend_30d_usd = 0.0
    spend_today_usd = 0.0
    spend_gpu_30d = 0.0
    spend_disk_30d = 0.0
    try:
        bill = _rp_request("GET", "billing")
        totals = (bill.get("metadata") or {}).get("totals") or {}
        spend_30d_usd = round(float(totals.get("totalAmount", 0.0)), 2)
        spend_gpu_30d = round(float(totals.get("podGpuAmount", 0.0)), 2)
        spend_disk_30d = round(float(totals.get("podDiskAmount", 0.0)), 2)
        today_prefix = now_dt.strftime("%Y-%m-%d")
        for rec in bill.get("records") or []:
            st = str(rec.get("startTime") or "")
            if st.startswith(today_prefix):
                spend_today_usd += float(rec.get("totalAmount", 0.0))
        spend_today_usd = round(spend_today_usd, 2)
    except Exception as exc:
        errors.append(f"billing: {exc}")

    pods: list[dict[str, Any]] = []
    try:
        pdata = _rp_request("GET", "pods")
        raw_pods = pdata if isinstance(pdata, list) else pdata.get("pods", [])
        pods = [_summarize_pod(p, now_dt) for p in raw_pods]
    except Exception as exc:
        errors.append(f"pods: {exc}")

    running_pods = [p for p in pods if p["status"] == "RUNNING"]
    active_hourly_usd = round(sum(p["total_per_hr"] for p in running_pods), 4)

    return {
        "online": len(errors) < 4,
        "configured": True,
        "balance_usd": balance_usd,
        "billing_mode": billing_mode,
        "spend_rate": spend_rate,
        "serverless_limit": serverless_limit,
        "spend_today_usd": spend_today_usd,
        "spend_30d_usd": spend_30d_usd,
        "spend_gpu_30d_usd": spend_gpu_30d,
        "spend_disk_30d_usd": spend_disk_30d,
        "active_hourly_usd": active_hourly_usd,
        "running_count": len(running_pods),
        "pods": pods,
        "tunnel": TUNNEL_MANAGER.status(),
        "bootstrap": BOOTSTRAP_STATE.snapshot(),
        "errors": errors,
    }


def list_runpod_pods() -> dict[str, Any]:
    """Backwards-compatible summary wrapper."""
    ov = get_runpod_overview()
    return {
        "online": ov["online"],
        "configured": ov["configured"],
        "pods": ov["pods"],
        "balance_usd": ov["balance_usd"],
        "active_hourly_usd": ov.get("active_hourly_usd", 0.0),
        "note": ov.get("note"),
        "error": "; ".join(ov.get("errors", [])) if ov.get("errors") else None,
    }


def list_h3_gpu_catalog() -> dict[str, Any]:
    """Return H3-capable GPUs (>= 40 GB VRAM) with live RunPod Secure pricing and recommended DCs."""
    rec_by_id = {g["id"]: g for g in RECOMMENDED_H3_GPUS}
    if os.getenv("THRUM_OFFLINE") == "1" or not has_runpod_key():
        return {
            "online": False,
            "gpus": [
                {
                    "id": g["id"],
                    "name": g["label"],
                    "memory_gb": g["min_vram_gb"],
                    "tier": g["tier"],
                    "notes": g["notes"],
                    "recommended": True,
                    "secure_price_hr": None,
                    "community_price_hr": None,
                    "disk_hr_180gb": round(DEFAULT_DISK_GB * DISK_RATE_PER_GB_MONTH / 720.0, 4),
                    "recommended_dcs": g["recommended_dcs"],
                }
                for g in RECOMMENDED_H3_GPUS
            ],
            "datacenters": [
                {"id": "CA-MTL-1", "region": "NORTH_AMERICA"},
                {"id": "CA-MTL-3", "region": "NORTH_AMERICA"},
                {"id": "CA-MTL-4", "region": "NORTH_AMERICA"},
                {"id": "EU-RO-1", "region": "EUROPE"},
                {"id": "US-KS-2", "region": "NORTH_AMERICA"},
                {"id": "US-TX-3", "region": "NORTH_AMERICA"},
            ],
        }

    cat = _rp_request("GET", "catalog/gpus")
    dcs_raw = _rp_request("GET", "catalog/datacenters").get("dataCenters", [])
    disk_hr = round(DEFAULT_DISK_GB * DISK_RATE_PER_GB_MONTH / 720.0, 4)

    gpus: list[dict[str, Any]] = []
    for g in cat.get("gpus", []):
        gid = g.get("id", "")
        mem = int(g.get("memory") or 0)
        if g.get("manufacturer") != "NVIDIA" or mem < 40:
            continue
        price = g.get("price") or {}
        sec_p = price.get("secure")
        com_p = price.get("community")
        if not sec_p and not com_p:
            continue
        rec = rec_by_id.get(gid)
        gpus.append(
            {
                "id": gid,
                "name": rec["label"] if rec else f"{gid} ({mem} GB)",
                "memory_gb": mem,
                "tier": rec["tier"] if rec else f"NVIDIA {mem} GB",
                "notes": rec["notes"] if rec else f"{mem} GB VRAM",
                "recommended": rec is not None,
                "secure_price_hr": round(float(sec_p), 3) if sec_p else None,
                "community_price_hr": round(float(com_p), 3) if com_p else None,
                "disk_hr_180gb": disk_hr,
                "recommended_dcs": rec["recommended_dcs"] if rec else ["CA-MTL-1", "CA-MTL-3"],
            }
        )

    # Sort recommended H3 GPUs first in curated order, then by secure price ascending
    rec_order = [g["id"] for g in RECOMMENDED_H3_GPUS]

    def _sort_key(item: dict[str, Any]) -> tuple[int, float]:
        if item["id"] in rec_order:
            return (0, float(rec_order.index(item["id"])))
        return (1, float(item["secure_price_hr"] or item["community_price_hr"] or 99.0))

    gpus.sort(key=_sort_key)
    dcs = [{"id": d["id"], "region": d.get("region", "")} for d in dcs_raw if d.get("id")]
    return {"online": True, "gpus": gpus, "datacenters": dcs}


# ---------- Local Controller SSH Key & Transport ----------


def ensure_ssh_key() -> tuple[Path, str]:
    """Create or load the local controller's dedicated RunPod ed25519 keypair."""
    RUNPOD_STATE_DIR.mkdir(parents=True, exist_ok=True)
    key_path = RUNPOD_STATE_DIR / "id_ed25519"
    pub_path = key_path.with_suffix(".pub")
    if not key_path.is_file() or not pub_path.is_file():
        sp.run(
            ["ssh-keygen", "-q", "-t", "ed25519", "-f", str(key_path), "-N", "", "-C", "thrum-playground-h3"],
            check=True,
        )
        os.chmod(key_path, 0o600)
    return key_path, pub_path.read_text(encoding="utf-8").strip()


def _ssh_args_for_pod(pod_data: dict[str, Any]) -> tuple[list[str], list[str], str]:
    direct = (pod_data.get("ssh") or {}).get("direct")
    if not direct or not direct.get("host") or not direct.get("port"):
        raise RuntimeError("Direct SSH endpoint not ready yet — wait ~30–90s while the container starts.")
    host_ip = str(ipaddress.ip_address(direct["host"]))
    port = str(int(direct["port"]))
    key_path, _ = ensure_ssh_key()
    hosts_file = RUNPOD_STATE_DIR / "known_hosts"
    common = [
        "-i", str(key_path),
        "-o", "IdentitiesOnly=yes",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=12",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"UserKnownHostsFile={hosts_file}",
    ]
    target = f"root@{host_ip}"
    return (["ssh", *common, "-p", port, target], ["scp", "-q", *common, "-P", port], target)


# ---------- Pod Create / Start / Stop / Terminate ----------


def create_h3_pod(
    *,
    gpu_id: str = "NVIDIA A40",
    datacenter_id: str | None = "CA-MTL-1",
    lease_minutes: int = 60,
    disk_gb: int = DEFAULT_DISK_GB,
    cloud: str = "SECURE",
    name: str | None = None,
) -> dict[str, Any]:
    """Rent a bounded RunPod GPU pod pre-wired with our controller's SSH public key and safety stopAt lease."""
    lease_minutes = max(15, min(360, int(lease_minutes)))
    disk_gb = max(120, min(300, int(disk_gb)))
    _, pub_key = ensure_ssh_key()
    pod_name = (name or f"thrum-h3-{secrets.token_hex(3)}").strip()[:48]
    expiry = datetime.now(timezone.utc) + timedelta(minutes=lease_minutes)

    spec: dict[str, Any] = {
        "name": pod_name,
        "image": DEFAULT_H3_IMAGE,
        "disk": disk_gb,
        "ports": ["22/tcp", "8188/http"],
        "cloud": cloud if cloud in ("SECURE", "COMMUNITY") else "SECURE",
        "gpu": {"id": gpu_id, "count": 1},
        "stopAt": expiry.isoformat(timespec="seconds"),
        "env": {"PUBLIC_KEY": pub_key},
    }
    if datacenter_id and datacenter_id != "ANY":
        spec["dataCenterIds"] = [datacenter_id]

    created = _rp_request("POST", "pods", body=spec, timeout=(15, 60))
    return _summarize_pod(created, datetime.now(timezone.utc))


def pod_lifecycle_action(pod_id: str, action: str, *, lease_minutes: int | None = 60) -> dict[str, Any]:
    """Run start | stop | restart | terminate on a specific RunPod pod."""
    act = action.lower().strip()
    if act not in ("start", "stop", "restart", "terminate", "delete"):
        raise ValueError(f"Unsupported pod action '{action}'")

    # Close active tunnel if we are stopping/terminating the tunneled pod
    if act in ("stop", "terminate", "delete"):
        if TUNNEL_MANAGER.pod_id == pod_id:
            TUNNEL_MANAGER.disconnect()

    if act in ("terminate", "delete"):
        _rp_request("DELETE", f"pods/{pod_id}")
        return {"ok": True, "pod_id": pod_id, "action": "terminate"}

    body: dict[str, Any] = {"action": act}
    if act == "start" and lease_minutes:
        lease_minutes = max(15, min(360, int(lease_minutes)))
        expiry = datetime.now(timezone.utc) + timedelta(minutes=lease_minutes)
        body["stopAt"] = expiry.isoformat(timespec="seconds")

    updated = _rp_request("POST", f"pods/{pod_id}/action", body=body)
    return {"ok": True, "pod_id": pod_id, "action": act, "pod": _summarize_pod(updated, datetime.now(timezone.utc))}


def stop_or_delete_runpod_pod(pod_id: str, *, delete: bool = True) -> dict[str, Any]:
    return pod_lifecycle_action(pod_id, "terminate" if delete else "stop")


# ---------- SSH Tunnel Manager (127.0.0.1:18188 -> pod 127.0.0.1:8188) ----------


class SSHTunnelManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: sp.Popen[bytes] | None = None
        self.pod_id: str | None = None
        self.local_port: int = DEFAULT_TUNNEL_PORT
        self.endpoint_url: str = f"http://127.0.0.1:{DEFAULT_TUNNEL_PORT}"
        self.error: str | None = None

    def _port_open(self, port: int) -> bool:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex(("127.0.0.1", port)) == 0

    def connect(self, pod_id: str, local_port: int = DEFAULT_TUNNEL_PORT) -> dict[str, Any]:
        pod_data = _rp_request("GET", f"pods/{pod_id}")
        if not pod_data:
            raise RuntimeError(f"Pod {pod_id} not found")
        ssh_cmd, _, _ = _ssh_args_for_pod(pod_data)
        with self._lock:
            self._disconnect_locked()
            cmd = [
                *ssh_cmd[:-1],
                "-N",
                "-o", "ExitOnForwardFailure=yes",
                "-o", "ServerAliveInterval=20",
                "-o", "ServerAliveCountMax=3",
                "-L", f"127.0.0.1:{local_port}:127.0.0.1:8188",
                ssh_cmd[-1],
            ]
            proc = sp.Popen(cmd, stdout=sp.DEVNULL, stderr=sp.PIPE)
            self._proc = proc
            self.pod_id = pod_id
            self.local_port = local_port
            self.endpoint_url = f"http://127.0.0.1:{local_port}"
            self.error = None

        # Wait briefly for local listening socket
        for _ in range(25):
            if proc.poll() is not None:
                err_txt = (proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else "").strip()
                with self._lock:
                    self._proc = None
                    self.pod_id = None
                    self.error = err_txt or "SSH tunnel exited immediately"
                raise RuntimeError(f"SSH tunnel failed: {self.error}")
            if self._port_open(local_port):
                break
            time.sleep(0.2)
        return self.status()

    def _disconnect_locked(self) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None
        self.pod_id = None

    def disconnect(self) -> dict[str, Any]:
        with self._lock:
            self._disconnect_locked()
            self.error = None
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        alive = self._proc is not None and self._proc.poll() is None
        if not alive and self._proc is not None:
            self._proc = None
            self.pod_id = None
        return {
            "connected": alive,
            "pod_id": self.pod_id if alive else None,
            "local_port": self.local_port,
            "endpoint_url": self.endpoint_url if alive else None,
            "error": self.error,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()


TUNNEL_MANAGER = SSHTunnelManager()


# ---------- Async MiniMax H3 Pod Bootstrapper ----------


class BootstrapTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "active": False,
            "pod_id": None,
            "phase": "idle",  # idle | waiting_ssh | uploading | downloading | starting_comfy | connecting_tunnel | ready | error
            "message": "",
            "logs": "",
            "endpoint_url": None,
        }

    def update(self, **patch: Any) -> None:
        with self._lock:
            self._state.update(patch)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)


BOOTSTRAP_STATE = BootstrapTracker()


def start_h3_bootstrap(pod_id: str, on_ready_callback=None) -> dict[str, Any]:
    """Upload pinned H3 setup script + model manifest, start remote setup, open SSH tunnel, and verify H3 node."""
    if not H3_LOCK_PATH.is_file():
        raise FileNotFoundError(f"Missing pinned MiniMax H3 manifest: {H3_LOCK_PATH}")

    BOOTSTRAP_STATE.update(
        active=True,
        pod_id=pod_id,
        phase="waiting_ssh",
        message="Waiting for pod RUNNING + direct SSH endpoint…",
        logs="",
        endpoint_url=None,
    )

    def _worker() -> None:
        try:
            # 1. Wait up to 4 min for direct SSH to come online
            pod_data = None
            for _ in range(60):
                pod_data = _rp_request("GET", f"pods/{pod_id}")
                if not pod_data:
                    raise RuntimeError("Pod disappeared before SSH became ready")
                st = str(pod_data.get("status", "")).upper()
                if st in ("EXITED", "TERMINATED", "ERROR"):
                    raise RuntimeError(f"Pod entered {st} state")
                direct = (pod_data.get("ssh") or {}).get("direct")
                if st == "RUNNING" and direct and direct.get("host") and direct.get("port"):
                    break
                BOOTSTRAP_STATE.update(message=f"Pod status: {st} — waiting for direct SSH…")
                time.sleep(4)
            else:
                raise RuntimeError("Timed out waiting for direct SSH on RunPod pod")

            ssh_cmd, scp_cmd, target = _ssh_args_for_pod(pod_data)

            # Wait briefly for sshd to accept connections
            for attempt in range(15):
                chk = sp.run(ssh_cmd + ["echo ok"], capture_output=True, text=True)
                if chk.returncode == 0:
                    break
                BOOTSTRAP_STATE.update(message=f"Waiting for SSH daemon ({attempt + 1}/15)…")
                time.sleep(3)
            else:
                raise RuntimeError("SSH port open but authentication failed (check that pod was launched with Playground key).")

            # 2. Upload bootstrap script + h3-models.json
            BOOTSTRAP_STATE.update(phase="uploading", message="Uploading MiniMax H3 bootstrap & pinned weight manifest…")
            RUNPOD_STATE_DIR.mkdir(parents=True, exist_ok=True)
            local_script = RUNPOD_STATE_DIR / "bootstrap_h3.py"
            local_script.write_text(REMOTE_BOOTSTRAP_SCRIPT, encoding="utf-8")

            sp.run(ssh_cmd + ["mkdir -p /root/thrum_h3"], check=True)
            sp.run(scp_cmd + [str(local_script), str(H3_LOCK_PATH), f"{target}:/root/thrum_h3/"], check=True)

            # 3. Start bootstrap in background on pod using venv with system site packages
            BOOTSTRAP_STATE.update(
                phase="downloading",
                message="Installing ComfyUI + downloading & SHA-256 verifying MiniMax H3 weights (~49 GB, ~2–4 min)…",
            )
            sp.run(
                ssh_cmd
                + [
                    "cd /root/thrum_h3 && "
                    "(test -d env || python3 -m venv --system-site-packages env) && "
                    "nohup env/bin/python -u bootstrap_h3.py > setup.log 2>&1 </dev/null &"
                ],
                check=True,
            )

            # 4. Poll setup.log until H3_COMFY_READY appears (up to 18 min for cold download)
            for _ in range(220):
                tail = sp.run(
                    ssh_cmd + ["tail -c 2500 /root/thrum_h3/setup.log 2>/dev/null || true"],
                    capture_output=True,
                    text=True,
                ).stdout
                BOOTSTRAP_STATE.update(logs=tail[-1800:])
                if "H3_COMFY_READY" in tail:
                    break
                if "Traceback (most recent call last):" in tail or "Checksum mismatch" in tail:
                    raise RuntimeError("Remote bootstrap failed — see pod logs.")
                if "[comfyui] Starting loopback" in tail:
                    BOOTSTRAP_STATE.update(phase="starting_comfy", message="Starting loopback ComfyUI & loading H3 nodes…")
                elif "[weights]" in tail:
                    BOOTSTRAP_STATE.update(phase="starting_comfy", message="Weights verified! Starting ComfyUI…")
                time.sleep(5)
            else:
                raise RuntimeError("Timed out waiting for MiniMax H3 bootstrap on pod.")

            # 5. Open SSH tunnel and verify MiniMaxH3ImageConditioning responds locally!
            BOOTSTRAP_STATE.update(phase="connecting_tunnel", message="Opening encrypted SSH tunnel to ComfyUI…")
            tinfo = TUNNEL_MANAGER.connect(pod_id, DEFAULT_TUNNEL_PORT)
            ep = tinfo["endpoint_url"]
            health = check_comfy_h3_health(ep)
            if not health.get("has_h3_node"):
                raise RuntimeError(f"Tunnel open at {ep}, but H3 node check returned: {health}")

            if on_ready_callback:
                on_ready_callback(ep)

            BOOTSTRAP_STATE.update(
                active=False,
                phase="ready",
                message=f"MiniMax H3 is live & wired to {ep}!",
                endpoint_url=ep,
            )
        except Exception as exc:
            BOOTSTRAP_STATE.update(
                active=False,
                phase="error",
                message=str(exc),
            )

    threading.Thread(target=_worker, daemon=True, name=f"h3-boot-{pod_id}").start()
    return BOOTSTRAP_STATE.snapshot()


def fetch_pod_logs(pod_id: str) -> dict[str, Any]:
    pod_data = _rp_request("GET", f"pods/{pod_id}")
    if not pod_data:
        raise RuntimeError(f"Pod {pod_id} not found")
    ssh_cmd, _, _ = _ssh_args_for_pod(pod_data)
    out = sp.run(
        ssh_cmd
        + [
            "echo '=== GPU ===' && nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null || true; "
            "echo '=== setup.log ===' && tail -n 25 /root/thrum_h3/setup.log 2>/dev/null || true; "
            "echo '=== comfy.log ===' && tail -n 25 /root/thrum_h3/comfy.log 2>/dev/null || true"
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    return {"pod_id": pod_id, "logs": out.stdout or out.stderr}


def h3_model_lock_summary() -> dict[str, Any]:
    if not H3_LOCK_PATH.is_file():
        return {"present": False, "files": {}}
    data = json.loads(H3_LOCK_PATH.read_text(encoding="utf-8"))
    return {
        "present": True,
        "repo": data.get("repo"),
        "revision": data.get("revision"),
        "files": {Path(k).parent.name: Path(k).name for k in data.get("files", {})},
    }


def check_comfy_h3_health(endpoint_url: str) -> dict[str, Any]:
    url = endpoint_url.strip().rstrip("/")
    if not url:
        return {"reachable": False, "has_h3_node": False, "error": "No ComfyUI endpoint URL set"}
    if os.getenv("THRUM_OFFLINE") == "1":
        return {"reachable": False, "has_h3_node": False, "error": "Offline mode (THRUM_OFFLINE=1)"}
    try:
        r = requests.get(f"{url}/object_info/MiniMaxH3ImageConditioning", timeout=(5, 10))
        if r.ok and "MiniMaxH3ImageConditioning" in r.text:
            return {"reachable": True, "has_h3_node": True, "endpoint": url}
        r2 = requests.get(f"{url}/system_stats", timeout=(5, 10))
        return {
            "reachable": r2.ok,
            "has_h3_node": False,
            "endpoint": url,
            "note": "ComfyUI reachable, but MiniMaxH3ImageConditioning node not detected yet.",
        }
    except Exception as exc:
        return {"reachable": False, "has_h3_node": False, "endpoint": url, "error": str(exc)[:180]}
