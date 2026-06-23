#!/usr/bin/env python3
"""b2_helper.py — minimal pure-Python Backblaze B2 uploader/downloader.

No rclone, no config file, no XDG dependency. Reads credentials straight
from the environment and talks to the B2 REST API via urllib. Exists so that
a vast.ai builder cell can ship its log + result marker + pull the small
source tarball EVEN WHEN rclone is broken (the failure mode that cost
snapshot builds #1 and #2: the `curl rclone.org/install.sh` step or rclone's
B2 auth flaked on the host, every rclone upload silently died via `|| true`,
the source-pull then tripped `set -e` and killed the onstart before the build
— leaving zero B2 artifacts to diagnose from).

Subcommands:
  put <local_path> <b2_bucket_relative_path>   upload
  get <b2_bucket_relative_path> <local_path>   download

Env (required for both): B2_APPLICATION_KEY_ID, B2_APPLICATION_KEY.
Optional: B2_BUCKET (default rullur-bench) — the bucket name.

Used by scripts/build_snapshot.py's onstart (embedded as base64 so the cell
has it before the source tarball is extracted). The dev-host B2 listings in
this repo's other scripts use the same REST calls; this is the standalone,
cell-side form.
"""
from __future__ import annotations
import base64
import hashlib
import json
import os
import sys
import urllib.request


def _authorize() -> tuple[str, str, str, str, str]:
    kid = os.environ.get("B2_APPLICATION_KEY_ID", "")
    key = os.environ.get("B2_APPLICATION_KEY", "")
    if not kid or not key:
        sys.exit("b2_helper: B2_APPLICATION_KEY_ID / B2_APPLICATION_KEY missing from env")
    raw = base64.b64encode(f"{kid}:{key}".encode()).decode()
    resp = urllib.request.urlopen(
        urllib.request.Request(
            "https://api.backblazeb2.com/b2api/v3/b2_authorize_account",
            headers={"Authorization": f"Basic {raw}"},
        ),
        timeout=30,
    )
    auth = json.loads(resp.read())
    storage = auth["apiInfo"]["storageApi"]
    api = storage["apiUrl"]
    # Friendly download base, e.g. https://f000.backblazeb2.com/file/<bucket>.
    download_base = storage["downloadUrl"]
    tok = auth["authorizationToken"]
    bucket = os.environ.get("B2_BUCKET", "rullur-bench")
    bid = json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                f"{api}/b2api/v3/b2_list_buckets",
                data=json.dumps({"accountId": auth["accountId"], "bucketName": bucket}).encode(),
                headers={"Authorization": tok, "Content-Type": "application/json"},
            ),
            timeout=30,
        ).read()
    )["buckets"][0]["bucketId"]
    return api, tok, bid, bucket, download_base


def _post(api: str, tok: str, path: str, body: dict, timeout: int = 30) -> dict:
    return json.loads(
        urllib.request.urlopen(
            urllib.request.Request(
                f"{api}/b2api/v3/{path}",
                data=json.dumps(body).encode(),
                headers={"Authorization": tok, "Content-Type": "application/json"},
            ),
            timeout=timeout,
        ).read()
    )


def put(local: str, b2_path: str) -> None:
    api, tok, bid, _, _ = _authorize()
    data = open(local, "rb").read()
    uu = _post(api, tok, "b2_get_upload_url", {"bucketId": bid})
    urllib.request.urlopen(
        urllib.request.Request(
            uu["uploadUrl"],
            data=data,
            headers={
                "Authorization": uu["authorizationToken"],
                "X-Bz-File-Name": b2_path,
                "Content-Type": "application/octet-stream",
                "X-Bz-Content-Sha1": hashlib.sha1(data).hexdigest(),
                "Content-Length": str(len(data)),
            },
        ),
        timeout=600,
    ).read()
    print(f"b2_helper put {b2_path} ({len(data)} bytes)")


def get(b2_path: str, local: str) -> None:
    _, tok, _, bucket, download_base = _authorize()
    # Friendly URL: <download_base>/file/<bucket>/<fileName>. download_base is
    # just the host (e.g. https://f000.backblazeb2.com). Auth with the account
    # token for private buckets.
    url = f"{download_base}/file/{bucket}/{b2_path}"
    req = urllib.request.Request(url, headers={"Authorization": tok})
    data = urllib.request.urlopen(req, timeout=600).read()
    with open(local, "wb") as f:
        f.write(data)
    print(f"b2_helper get {b2_path} -> {local} ({len(data)} bytes)")


def main() -> int:
    if len(sys.argv) < 4:
        sys.exit("usage: b2_helper.py put|get <src> <dst>")
    op, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    if op == "put":
        put(a, b)
    elif op == "get":
        get(a, b)
    else:
        sys.exit(f"b2_helper: unknown op {op!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())