#!/usr/bin/env python3
"""vast_cleanup.py — Destroy Vast.ai instances and optionally purge instance storage.

Usage:
    # Destroy a specific instance by ID
    python scripts/vast_cleanup.py destroy --instance-id 12345

    # Destroy all instances matching a label (e.g., rullur-benchmark)
    python scripts/vast_cleanup.py destroy --label rullur-benchmark

    # List all active instances
    python scripts/vast_cleanup.py list

    # Destroy all active instances (DANGER)
    python scripts/vast_cleanup.py destroy-all --force
"""

import argparse
import json
import os
import sys

import requests

VAST_API_URL = "https://console.vast.ai/api/v0"


def api_headers() -> dict[str, str]:
    api_key = os.environ.get("VAST_AI_API_KEY")
    if not api_key:
        print("error: VAST_AI_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return {"Authorization": f"Bearer {api_key}"}


def list_instances(label: str | None = None) -> list[dict]:
    """List current instances, optionally filtered by label."""
    headers = api_headers()
    resp = requests.get(f"{VAST_API_URL}/instances", headers=headers, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    instances = data.get("instances", [])
    if label:
        instances = [i for i in instances if label in i.get("label", "")]
    return instances


def destroy_instance(instance_id: int) -> bool:
    """Destroy a single instance."""
    headers = api_headers()
    resp = requests.delete(
        f"{VAST_API_URL}/instances/{instance_id}/",
        headers=headers,
        timeout=30,
    )
    if resp.status_code == 200:
        print(f"Destroyed instance {instance_id}")
        return True
    else:
        print(f"Failed to destroy instance {instance_id}: {resp.status_code} {resp.text}", file=sys.stderr)
        return False


def cmd_list(args: argparse.Namespace) -> int:
    instances = list_instances(label=args.label)
    if not instances:
        print("No active instances found.")
        return 0

    print(f"{'ID':>8}  {'Machine ID':>10}  {'GPU':>12}  {'Status':>10}  {'Label'}")
    for i in instances:
        print(
            f"{i.get('id', '?'):>8}  "
            f"{i.get('machine_id', '?'):>10}  "
            f"{i.get('gpu_name', '?'):>12}  "
            f"{i.get('actual_status', '?'):>10}  "
            f"{i.get('label', '')}"
        )
    return 0


def cmd_destroy(args: argparse.Namespace) -> int:
    if args.instance_id:
        ok = destroy_instance(args.instance_id)
        return 0 if ok else 1

    if args.label:
        instances = list_instances(label=args.label)
        if not instances:
            print(f"No instances matching label '{args.label}'")
            return 0

        print(f"Found {len(instances)} instance(s) with label '{args.label}':")
        for i in instances:
            print(f"  {i.get('id')}  {i.get('gpu_name')}  {i.get('actual_status')}")

        if not args.force:
            confirm = input("Destroy all? [y/N]: ")
            if confirm.lower() not in ("y", "yes"):
                print("Aborted.")
                return 1

        ok_count = 0
        for i in instances:
            if destroy_instance(i["id"]):
                ok_count += 1
        print(f"Destroyed {ok_count}/{len(instances)} instances.")
        return 0 if ok_count == len(instances) else 1

    print("error: specify --instance-id or --label", file=sys.stderr)
    return 1


def cmd_destroy_all(args: argparse.Namespace) -> int:
    instances = list_instances()
    if not instances:
        print("No active instances.")
        return 0

    print(f"Found {len(instances)} active instance(s):")
    for i in instances:
        print(f"  {i.get('id')}  {i.get('gpu_name')}  {i.get('actual_status')}")

    if not args.force:
        confirm = input("Destroy ALL active instances? [y/N]: ")
        if confirm.lower() not in ("y", "yes"):
            print("Aborted.")
            return 1

    ok_count = 0
    for i in instances:
        if destroy_instance(i["id"]):
            ok_count += 1
    print(f"Destroyed {ok_count}/{len(instances)} instances.")
    return 0 if ok_count == len(instances) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Vast.ai instance cleanup")
    sub = parser.add_subparsers(dest="command", required=True)

    listp = sub.add_parser("list", help="List active instances")
    listp.add_argument("--label", default=None, help="Filter by label")

    destroy = sub.add_parser("destroy", help="Destroy instance(s)")
    destroy.add_argument("--instance-id", type=int, default=None, help="Instance ID")
    destroy.add_argument("--label", default=None, help="Destroy by label")
    destroy.add_argument("--force", action="store_true", help="Skip confirmation")

    destroy_all = sub.add_parser("destroy-all", help="Destroy ALL active instances")
    destroy_all.add_argument("--force", action="store_true", help="Skip confirmation")

    args = parser.parse_args()

    if args.command == "list":
        sys.exit(cmd_list(args))
    elif args.command == "destroy":
        sys.exit(cmd_destroy(args))
    elif args.command == "destroy-all":
        sys.exit(cmd_destroy_all(args))


if __name__ == "__main__":
    main()
