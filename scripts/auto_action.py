#!/usr/bin/env python3
"""auto_action.py — Turn triage findings into GitHub issues / draft PRs.

Honors the `autonomy` setting in `scripts/run_plan.yaml`:

  report-only  → just print a markdown summary, no GH writes
  file-issues  → open GH issues for confirmed regressions + release blockers
  draft-prs    → as above plus open a draft PR for findings whose `signal`
                 matches a row in `fix_mappings:`

Idempotence is enforced via GitHub labels:
  - Every issue / PR opened by this script is tagged `autonomous-run` and
    `cell:<cell_id>` and `signal:<signal>`.
  - Before opening, we search for existing open issues/PRs with the same
    (cell, signal) labels and update them rather than re-filing.

Safety rails:
  - Draft PRs are **always** opened against a fresh branch
    `autonomous/<run_id>/<cell_id>/<signal-slug>` so the main branch is
    never modified by this script directly.
  - PRs are created with `--draft`. No auto-merge logic lives here.
  - The script's only `gh` write surfaces are `issue create`, `issue
    comment`, `pr create`, `pr comment`. No `pr merge`, no branch deletes.
  - If `gh` CLI is unavailable, the script prints what it would have done
    and exits 0 — never a hard failure that blocks the orchestrator.

Inputs:
  --findings PATH    findings.json from triage_run.py
  --run-id ID        the run that produced these findings (used in body)

Output:
  prints actions taken to stdout
  exits 0 unless --strict and any release_blocker remained unactioned
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    print("error: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "run_plan.yaml"


def _load_plan() -> dict[str, Any]:
    with open(PLAN_PATH) as fp:
        return yaml.safe_load(fp)


def _gh_available() -> bool:
    return shutil.which("gh") is not None


def _slugify(s: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9._-]+", "-", s).strip("-")
    return s[:48]


def _gh(args: list[str]) -> tuple[int, str, str]:
    """Run `gh` with args. Returns (rc, stdout, stderr). Never raises."""
    p = subprocess.run(args, capture_output=True, text=True, check=False)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def _find_existing(labels: list[str]) -> str | None:
    """Return the URL of an open issue/PR matching ALL given labels, or None."""
    label_args: list[str] = []
    for lbl in labels:
        label_args.extend(["--label", lbl])
    rc, out, _ = _gh(
        ["gh", "issue", "list", "--state", "open", "--json", "url,labels", "--limit", "50"]
        + label_args
    )
    if rc != 0:
        return None
    try:
        items = json.loads(out)
    except json.JSONDecodeError:
        return None
    # gh's --label filter is OR, not AND, so we double-check client-side.
    label_set = set(labels)
    for it in items:
        item_labels = {l["name"] for l in (it.get("labels") or [])}
        if label_set.issubset(item_labels):
            return it.get("url")
    return None


def _issue_body(finding: dict[str, Any], run_id: str) -> str:
    """Markdown body for the issue/PR. Concise; rich evidence lives in the run artifacts."""
    fm = finding.get("fix_mapping") or {}
    lines = [
        f"**Cell:** `{finding['cell_id']}`",
        f"**Signal:** `{finding['signal']}`",
        f"**Severity:** `{finding['severity']}`",
        f"**Run:** `{run_id}`",
        "",
        "## Summary",
        finding["summary"],
        "",
        "## Evidence",
        "```json",
        json.dumps(finding.get("evidence") or {}, indent=2),
        "```",
    ]
    if fm:
        lines += [
            "",
            "## Suggested target",
            f"- File: `{fm.get('target')}`",
            f"- Swimlane: `{fm.get('swimlane')}`",
        ]
        if fm.get("note"):
            lines.append(f"- Note: {fm['note']}")
    lines += [
        "",
        "---",
        "_Filed by `auto_action.py` from the autonomous vast.ai pipeline._",
        "_Run plan: `scripts/run_plan.yaml`. Findings: `findings.json` in run artifacts._",
    ]
    return "\n".join(lines)


def _action_file_issue(finding: dict[str, Any], run_id: str, dry_run: bool) -> dict[str, Any]:
    labels = [
        "autonomous-run",
        f"cell:{finding['cell_id']}",
        f"signal:{finding['signal']}",
        f"severity:{finding['severity']}",
    ]
    existing = _find_existing(labels)
    if existing:
        body = (
            f"Re-confirmed in run `{run_id}`.\n\n"
            f"Latest summary: {finding['summary']}\n\n"
            f"Confirmation runs: {finding.get('confirmation_runs', 1)}"
        )
        if dry_run:
            print(f"[dry-run] would comment on existing issue: {existing}")
            return {"action": "would_comment", "url": existing}
        rc, _out, err = _gh(["gh", "issue", "comment", existing, "--body", body])
        if rc != 0:
            print(f"warn: failed to comment on {existing}: {err}", file=sys.stderr)
            return {"action": "comment_failed", "url": existing, "error": err}
        return {"action": "commented", "url": existing}

    title = f"[auto] {finding['signal']} on {finding['cell_id']}"
    body = _issue_body(finding, run_id)
    if dry_run:
        print(f"[dry-run] would create issue: {title}")
        return {"action": "would_create_issue", "title": title}
    label_args: list[str] = []
    for lbl in labels:
        label_args.extend(["--label", lbl])
    rc, out, err = _gh(
        ["gh", "issue", "create", "--title", title, "--body", body] + label_args
    )
    if rc != 0:
        print(f"warn: failed to open issue: {err}", file=sys.stderr)
        return {"action": "issue_failed", "error": err}
    return {"action": "issue_created", "url": out}


def _action_draft_pr(finding: dict[str, Any], run_id: str, dry_run: bool) -> dict[str, Any]:
    """Open a draft PR placeholder against a fresh branch.

    We don't write code here — that's the human's job, or a follow-up
    Claude run. What we do is set up the branch + draft PR so the next
    person (or agent) opens the file we already know to be the culprit
    and starts from a primed context.
    """
    fm = finding.get("fix_mapping") or {}
    target = fm.get("target", "unknown")
    branch = (
        f"autonomous/{_slugify(run_id)}/{_slugify(finding['cell_id'])}/"
        f"{_slugify(finding['signal'])}"
    )

    if dry_run:
        print(f"[dry-run] would open draft PR on branch {branch} targeting {target}")
        return {"action": "would_open_pr", "branch": branch, "target": target}

    # Resolve HEAD without modifying the working tree.
    p = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True)
    if p.returncode != 0:
        return {"action": "pr_failed", "error": "could not resolve HEAD"}
    sha = p.stdout.strip()

    # Create branch without checkout.
    p = subprocess.run(
        ["git", "branch", branch, sha], capture_output=True, text=True
    )
    if p.returncode != 0 and "already exists" not in p.stderr:
        return {"action": "pr_failed", "error": p.stderr.strip()}

    p = subprocess.run(["git", "push", "-u", "origin", branch], capture_output=True, text=True)
    if p.returncode != 0:
        return {"action": "pr_failed", "error": p.stderr.strip()}

    title = f"[auto-draft] {finding['signal']} on {finding['cell_id']}"
    body = (
        _issue_body(finding, run_id)
        + "\n\n## What this PR is\n\n"
        + "This is a **draft scaffold** opened by the autonomous pipeline. "
        + "It targets the file `" + target + "` based on the fix_mapping in "
        + "`scripts/run_plan.yaml`. The pipeline has **not** written any code; "
        + "a human or a follow-up agent owns the actual fix.\n"
    )
    labels = [
        "autonomous-run",
        f"cell:{finding['cell_id']}",
        f"signal:{finding['signal']}",
        f"severity:{finding['severity']}",
    ]
    label_args: list[str] = []
    for lbl in labels:
        label_args.extend(["--label", lbl])
    rc, out, err = _gh(
        ["gh", "pr", "create", "--draft", "--title", title, "--body", body, "--head", branch]
        + label_args
    )
    if rc != 0:
        return {"action": "pr_failed", "error": err}
    return {"action": "pr_created", "url": out, "branch": branch}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--findings", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument(
        "--dry-run", action="store_true", help="print planned actions; do not call gh"
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit non-zero if any release_blocker finding could not be actioned",
    )
    args = parser.parse_args()

    plan = _load_plan()
    autonomy = plan.get("autonomy", "report-only")
    findings_doc = json.loads(Path(args.findings).read_text())
    findings = findings_doc.get("findings") or []

    # Always emit the human-readable summary regardless of autonomy.
    print(f"\n=== Triage summary: run {args.run_id} ===")
    print(f"Findings: {len(findings)}")
    by_sev: dict[str, int] = {}
    for f in findings:
        by_sev[f["severity"]] = by_sev.get(f["severity"], 0) + 1
    for sev, n in sorted(by_sev.items()):
        print(f"  {sev}: {n}")
    print()

    if autonomy == "report-only":
        print("autonomy=report-only → no GH writes")
        return 0
    if not _gh_available():
        print("warn: gh CLI not available; running in dry-run mode")
        args.dry_run = True

    actions = []
    unactioned_blockers = 0
    for finding in findings:
        sev = finding["severity"]
        if sev not in {"regression", "release_blocker"}:
            continue
        is_fixable = (
            autonomy == "draft-prs" and (finding.get("fix_mapping") or {}).get("target")
        )
        if is_fixable:
            result = _action_draft_pr(finding, args.run_id, args.dry_run)
        else:
            result = _action_file_issue(finding, args.run_id, args.dry_run)
        actions.append({"finding": finding["signal"], "cell_id": finding["cell_id"], **result})
        if sev == "release_blocker" and result.get("action", "").endswith("_failed"):
            unactioned_blockers += 1

    print(json.dumps({"autonomy": autonomy, "actions": actions}, indent=2))
    return 22 if (args.strict and unactioned_blockers > 0) else 0


if __name__ == "__main__":
    sys.exit(main())
