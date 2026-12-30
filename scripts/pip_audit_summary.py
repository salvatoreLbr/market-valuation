#!/usr/bin/env python3
"""Summarizes the JSON output of pip-audit.

For every vulnerable package it shows the lowest version that fixes ALL the
vulnerabilities found, considering that pip-audit may propose fixes on several
release branches (e.g. 1.92.2, 1.93.2, 1.94.3...).

Usage:
    python pip_audit_summary.py [pip_audit.json] [--strict]

--strict: exit with code 1 if there are vulnerabilities (useful in CI).
"""

import json
import re
import sys
from pathlib import Path

try:
    from packaging.version import InvalidVersion, Version

    def version_key(v: str):
        try:
            return (1, Version(v))
        except InvalidVersion:
            return (0, _fallback_key(v))

    def branch(v: str):
        try:
            return Version(v).release[:2]
        except InvalidVersion:
            return _fallback_key(v)[:2]
except ImportError:  # packaging not installed: simple numeric comparison

    def version_key(v: str):
        return (0, _fallback_key(v))

    def branch(v: str):
        return _fallback_key(v)[:2]


def _fallback_key(v: str):
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", v))


def is_fixed_by(target: str, fixes: list[str]) -> bool:
    """True if `target` includes the fix of a vulnerability.

    It is fixed if target is >= the highest fix, or if there is a fix on the same
    major.minor branch as target and not higher than target.
    """
    tk, tb = version_key(target), branch(target)
    if tk >= version_key(max(fixes, key=version_key)):
        return True
    return any(branch(f) == tb and version_key(f) <= tk for f in fixes)


def pick_target(current: str, vulns: list[dict]) -> str | None:
    """Lowest version above the current one that fixes all the vulnerabilities."""
    fix_lists = [v["fix_versions"] for v in vulns if v.get("fix_versions")]
    if not fix_lists:
        return None
    candidates = sorted(
        {f for fl in fix_lists for f in fl if version_key(f) > version_key(current)},
        key=version_key,
    )
    for cand in candidates:
        if all(is_fixed_by(cand, fl) for fl in fix_lists):
            return cand
    return None


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    path = Path(args[0] if args else "pip_audit.json")

    if not path.exists():
        print(f"[security-check] File {path} not found.")
        return 1 if strict else 0

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"Reading {path.absolute()}")  # noqa: T201
    except json.JSONDecodeError as exc:
        print(f"[security-check] Invalid JSON in {path}: {exc}")
        return 1

    # Recent versions of pip-audit use {"dependencies": [...]}, older ones a plain list.
    deps = data.get("dependencies", []) if isinstance(data, dict) else data

    rows, no_fix, skipped = [], [], []
    for dep in deps:
        if "skip_reason" in dep:
            skipped.append((dep.get("name", "?"), dep["skip_reason"]))
            continue
        # pip-audit can list the same vulnerability more than once
        vulns = list({v["id"]: v for v in dep.get("vulns") or []}.values())
        if not vulns:
            continue
        name, current = dep["name"], dep.get("version", "?")
        target = pick_target(current, vulns)
        unfixable = [v["id"] for v in vulns if not v.get("fix_versions")]
        if target:
            rows.append((name, current, target, len(vulns) - len(unfixable)))
        if unfixable or (target is None and len(unfixable) < len(vulns)):
            no_fix.append((name, current, unfixable or [v["id"] for v in vulns]))

    if not rows and not no_fix:
        print("[security-check] ✅ No vulnerabilities found by pip-audit.")
        for name, reason in skipped:
            print(f"  (skipped {name}: {reason})")
        return 0

    if rows:
        w = max(len("Package"), *(len(r[0]) for r in rows)) + 2
        print("\n[security-check] ⚠️  Updates recommended by pip-audit:\n")
        print(f"  {'Package':<{w}}{'Current':<14}{'Target':<14}Vulnerabilities")
        print(f"  {'-' * (w + 43)}")
        for name, current, target, n in sorted(rows):
            print(f"  {name:<{w}}{current:<14}{target:<14}{n}")
        pins = " ".join(f'"{n}=={t}"' for n, _, t, _ in sorted(rows))
        print(f"\n  Suggested command:\n    uv add {pins}\n")

    if no_fix:
        print("[security-check] ❗ Vulnerabilities without an available fix:\n")
        for name, current, ids in sorted(no_fix):
            print(f"  {name} {current}: {', '.join(ids)}")
        print()

    for name, reason in skipped:
        print(f"  (skipped {name}: {reason})")

    return 1 if strict else 0


if __name__ == "__main__":
    sys.exit(main())
