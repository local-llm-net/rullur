#!/usr/bin/env python3
"""5-minute network gate for Vast.ai instances.

SSHes into a freshly-rented instance, runs quick health checks,
measures Hetzner sync speed, and reports go/no-go.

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

HETZNER_TEST_URL = "https://s3.example.com/rullur-benchmark-grid/healthcheck.bin"
# ^ Replace with your actual Hetzner endpoint + a small test file.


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
    # Parse "Cuda compilation tools, release 12.1"
    version = None
    for line in out.splitlines():
        if "release" in line.lower():
            parts = line.split()
            for i, p in enumerate(parts):
                if p.lower() == "release":
                    version = parts[i + 1].strip(",") if i + 1 < len(parts) else None
    return {"ok": True, "version": version, "raw": out}


def check_sync_speed(host: str, key: str, user: str, endpoint: str, bucket: str) -> dict[str, Any]:
    """Measure rclone copy speed from Hetzner to /dev/null on instance."""
    # Write a small rclone config snippet remotely
    config_cmd = (
        f"mkdir -p ~/.config/rclone && "
        f"cat > ~/.config/rclone/rullur.conf <<'EOF'\n"
        f"[hetzner]\n"
        f"type = s3\n"
        f"provider = Other\n"
        f"env_auth = false\n"
        f"access_key_id = {os.environ.get('HETZNER_ACCESS_KEY', '')}\n"
        f"secret_access_key = {os.environ.get('HETZNER_SECRET_KEY', '')}\n"
        f"endpoint = {endpoint}\n"
        f"EOF"
    )
    ssh_cmd(host, key, user, config_cmd)

    # Download a 100MB test file to /dev/null via rclone
    test_path = f"{bucket}/healthcheck/100mb.bin"
    rc, out, err = ssh_cmd(
        host, key, user,
        f"rclone copy --progress hetzner:{test_path} /tmp/rullur_healthcheck && rm -rf /tmp/rullur_healthcheck",
        timeout=120,
    )
    # Simple heuristic: if it returns 0 within timeout, pass
    if rc != 0:
        return {"ok": False, "error": err or out}
    return {"ok": True}


def gate(host: str, key: str, user: str, endpoint: str, bucket: str) -> dict[str, Any]:
    """Run all checks and return a verdict."""
    result = {
        "host": host,
        "timestamp": time.time(),
        "verdict": "unknown",
        "checks": {},
    }

    # 1. nvidia-smi
    nvidia = check_nvidia(host, key, user)
    result["checks"]["nvidia"] = nvidia

    # 2. CUDA version
    cuda = check_cuda_version(host, key, user)
    result["checks"]["cuda"] = cuda

    # 3. Sync speed (basic)
    sync = check_sync_speed(host, key, user, endpoint, bucket)
    result["checks"]["sync"] = sync

    # Verdict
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
    parser.add_argument("--endpoint", default=os.environ.get("HETZNER_ENDPOINT", ""), help="Hetzner S3 endpoint")
    parser.add_argument("--bucket", default=os.environ.get("HETZNER_BUCKET", "rullur-benchmark-grid"), help="Bucket name")
    parser.add_argument("--output", default=None, help="JSON file to write")
    args = parser.parse_args()

    result = gate(args.host, args.ssh_key, args.user, args.endpoint, args.bucket)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
    else:
        json.dump(result, sys.stdout, indent=2)

    sys.exit(0 if result["verdict"] == "pass" else 1)


if __name__ == "__main__":
    main()
