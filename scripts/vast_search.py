#!/usr/bin/env python3
"""Vast.ai instance search + rank for benchmark grid execution.

Usage:
    python scripts/vast_search.py --gpu "RTX 4090" --count 5
    python scripts/vast_search.py --gpu "A100|H100" --min-cuda 12.1 --verified

Outputs JSON to stdout; each row is a candidate instance with score.
"""

import argparse
import json
import os
import sys
from typing import Any

import requests

VAST_API_URL = "https://console.vast.ai/api/v0"
DEFAULT_FILTERS = {
    "verified": {"eq": True},
    "external": {"eq": False},
    "rentable": {"eq": True},
}


def search_offers(
    gpu_name: str | None = None,
    min_cuda: float | None = None,
    min_disk: int = 200,
    min_inet_up: float = 0.0,
    min_inet_down: float = 0.0,
    min_gpu_ram: int | None = None,
    max_price: float | None = None,
) -> list[dict[str, Any]]:
    """Query Vast.ai /bundles endpoint and return scored offers."""
    api_key = os.environ.get("VAST_AI_API_KEY")
    if not api_key:
        print("error: VAST_AI_API_KEY not set", file=sys.stderr)
        sys.exit(1)

    headers = {"Authorization": f"Bearer {api_key}"}
    query = DEFAULT_FILTERS.copy()
    if gpu_name:
        # Vast filter uses regex for gpu_name
        query["gpu_name"] = {"eq": gpu_name}
    if min_cuda:
        query["cuda_max_good"] = {"gte": min_cuda}
    if min_gpu_ram:
        query["gpu_ram"] = {"gte": min_gpu_ram}
    if min_inet_up > 0:
        query["inet_up"] = {"gte": min_inet_up}
    if min_inet_down > 0:
        query["inet_down"] = {"gte": min_inet_down}
    if min_disk:
        query["disk_space"] = {"gte": min_disk}
    if max_price:
        query["dph_total"] = {"lte": max_price}

    payload = {
        "select": "*",
        "filters": query,
        "order": [["dph_total", "asc"]],
        "type": "ask",
    }

    resp = requests.post(
        f"{VAST_API_URL}/bundles",
        headers=headers,
        json=payload,
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    if not data.get("success"):
        print(f"error: Vast API returned failure: {data}", file=sys.stderr)
        sys.exit(1)

    offers = data.get("offers", [])
    scored = []
    for offer in offers:
        score = score_offer(offer)
        scored.append({**offer, "_score": score})

    scored.sort(key=lambda x: x["_score"], reverse=True)
    return scored


def score_offer(offer: dict[str, Any]) -> float:
    """Heuristic score: prefer cheap, fast inet, high CUDA, lots of GPU RAM."""
    dph = offer.get("dph_total", 0.0) or 0.01
    inet_up = offer.get("inet_up", 0.0) or 0.0
    inet_down = offer.get("inet_down", 0.0) or 0.0
    cuda = offer.get("cuda_max_good", 0.0) or 0.0
    gpu_ram = offer.get("gpu_ram", 0) or 0
    num_gpus = offer.get("num_gpus", 1) or 1

    # Value per dollar
    value = (gpu_ram * num_gpus * cuda * (inet_up + inet_down + 1.0)) / dph
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description="Search Vast.ai instances")
    parser.add_argument("--gpu", default=None, help="GPU name regex (e.g. RTX 4090|A100)")
    parser.add_argument("--min-cuda", type=float, default=None, help="Minimum CUDA version")
    parser.add_argument("--min-gpu-ram", type=int, default=None, help="Minimum GPU RAM (MB)")
    parser.add_argument("--max-price", type=float, default=None, help="Max $/hr")
    parser.add_argument("--disk", type=int, default=200, help="Min disk space (GB)")
    parser.add_argument("--count", type=int, default=10, help="Number of results")
    parser.add_argument("--verified", action="store_true", default=True, help="Verified hosts only")
    parser.add_argument("--output", default=None, help="Write JSON to file")
    args = parser.parse_args()

    offers = search_offers(
        gpu_name=args.gpu,
        min_cuda=args.min_cuda,
        min_disk=args.disk,
        min_gpu_ram=args.min_gpu_ram,
        max_price=args.max_price,
    )

    trimmed = offers[: args.count]
    out = {
        "count": len(trimmed),
        "offers": [
            {
                "id": o.get("id"),
                "machine_id": o.get("machine_id"),
                "host_id": o.get("host_id"),
                "gpu_name": o.get("gpu_name"),
                "num_gpus": o.get("num_gpus"),
                "gpu_ram": o.get("gpu_ram"),
                "cuda_max_good": o.get("cuda_max_good"),
                "inet_up": o.get("inet_up"),
                "inet_down": o.get("inet_down"),
                "disk_space": o.get("disk_space"),
                "dph_total": o.get("dph_total"),
                "score": o.get("_score"),
                "verification": o.get("verification"),
            }
            for o in trimmed
        ],
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(out, f, indent=2)
    else:
        json.dump(out, sys.stdout, indent=2)


if __name__ == "__main__":
    main()
