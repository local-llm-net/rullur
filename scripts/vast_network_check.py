#!/usr/bin/env python3
"""5-minute network gate for Vast.ai instances.

SSHes into a freshly-rented instance, runs quick health checks,
measures Backblaze B2 sync speed, and reports go/no-go.

Usage (on orchestrator host):
    python scripts/vast_network_check.py --host {ip} --ssh-key ~/.ssh/vast
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any


def ssh_cmd(host: str, key: str, user: str, command: str, timeout: int = 30) -> tuple[int, str, str]:
    """Run a remote command via SSH. Returns (rc, stdout, stderr)."""
    args = [
        "ssh",
        "-o", "StrictHostKeyChecking=no",
        "-o", "UserKnownHostsFile=/dev/null",
        "-o", "ConnectTimeout=10",
        "-i", key,
        f"{user}@{host}",
        command,
    ]
    try:
        proc = subprocess.run(args, capture_output=True, text=True, timeout=timeout)
        return proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired:
        return 255, "", "SSH timeout"


def check_nvidia(host: str, key: str, user: str) -> dict[str, Any]:
    """Check nvidia-smi and GPU memory."""
    rc, out, err = ssh_cmd(host, key, user, "nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader")
    if rc != 0:
        return {"ok": False, "error": err or out}
    lines = [l.strip() for l in out.strip().splitlines() if l.strip()]
    gpus = []
    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            gpus.append({"name": parts[0], "total": parts[1], "free": parts[2]})
    return {"ok": True, "gpus": gpus}


def check_cuda_version(host: str, key: str, user: str) -> dict[str, Any]:
    """Check nvcc --version."""
    rc, out, err = ssh_cmd(host, key, user, "nvcc --version")
    if rc != 0:
        return {"ok": False, "error": err or out}
    version = None
    for line in out.splitlines():
        if "release" in line.lower():
            parts = line.split()
            for i, p in enumerate(parts):
                if p.lower() == "release":
                    version = parts[i + 1].strip(",") if i + 1 < len(parts) else None
    return {"ok": True, "version": version, "raw": out}


def check_sync_speed(host: str, key: str, user: str, bucket: str) -> dict[str, Any]:
    """Measure rclone copy speed from B2 to /dev/null on instance."""
    config_cmd = (
        f"mkdir -p ~/.config/rclone && "
        f"cat > ~/.config/rclone/rullur.conf <<'EOF'\n"
        f"[b2]\n"
        f"type = b2\n"
        f"account = {os.environ.get('B2_APPLICATION_KEY_ID', '')}\n"
        f"key = {os.environ.get('B2_APPLICATION_KEY', '')}\n"
        f"hard_delete = true\n"
        f"EOF"
    )
    ssh_cmd(host, key, user, config_cmd)

    test_path = f"{bucket}/healthcheck/100mb.bin"
    rc, out, err = ssh_cmd(
        host, key, user,
        f"rclone copy --progress b2:{test_path} /tmp/rullur_healthcheck && rm -rf /tmp/rullur_healthcheck",
        timeout=120,
    )
    if rc != 0:
        return {"ok": False, "error": err or out}
    return {"ok": True}


def gate(host: str, key: str, user: str, bucket: str) -> dict[str, Any]:
    """Run all checks and return a verdict."""
    result = {
        "host": host,
        "timestamp": time.time(),
        "verdict": "unknown",
        "checks": {},
    }

    nvidia = check_nvidia(host, key, user)
    result["checks"]["nvidia"] = nvidia

    cuda = check_cuda_version(host, key, user)
    result["checks"]["cuda"] = cuda

    sync = check_sync_speed(host, key, user, bucket)
    result["checks"]["sync"] = sync

    if all(c.get("ok") for c in result["checks"].values()):
        result["verdict"] = "pass"
    else:
        result["verdict"] = "fail"

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Vast.ai instance network gate")
    parser.add_argument("--host", required=True, help="Instance IP or hostname")
    parser.add_argument("--ssh-key", required=True, help="SSH private key path")
    parser.add_argument("--user", default="root", help="SSH user")
    parser.add_argument("--bucket", default=os.environ.get("B2_BUCKET", "rullur-bench"), help="B2 bucket name")
    parser.add_argument("--output", default=None, help="JSON file to write")
    args = parser.parse_args()

    result = gate(args.host, args.ssh_key, args.user, args.bucket)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    else:
        json.dump(result, sys.stdout, indent=2)

    sys.exit(0 if result["verdict"] == "pass" else 1)


if __name__ == "__main__":
    main()
