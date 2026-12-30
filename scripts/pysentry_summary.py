#!/usr/bin/env python3
"""Summarizes the JSON output of pysentry.

Groups the fix suggestions by package and shows only the final version (the highest
suggested), with the number of vulnerabilities fixed. Then lists the vulnerabilities
without a suggested fix.

Usage:
    python pysentry_summary.py [pysentry_check.json] [--strict]

--strict: exit with code 1 if there are vulnerabilities (useful in CI).
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    from packaging.version import Version as _Version

    def version_key(v: str):
        try:
            return (1, _Version(v))
        except Exception:
            return (0, _fallback_key(v))
except ImportError:  # packaging not installed: simple numeric comparison

    def version_key(v: str):
        return (0, _fallback_key(v))


def _fallback_key(v: str):
    return tuple(int(p) if p.isdigit() else 0 for p in re.split(r"[.\-+]", v))


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    strict = "--strict" in sys.argv
    path = Path(args[0] if args else "pysentry_check.json")

    if not path.exists():
        print(f"[security-check] File {path} not found.")
        return 1 if strict else 0

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"Reading {path.absolute()}")  # noqa: T201
    except json.JSONDecodeError as exc:
        print(f"[security-check] Invalid JSON in {path}: {exc}")
        return 1

    suggestions = data.get("fix_suggestions") or []
    vulnerabilities = data.get("vulnerabilities") or []

    grouped = defaultdict(lambda: {"current": set(), "target": None, "vulns": set()})
    for s in suggestions:
        name = s.get("package_name")
        target = s.get("suggested_version")
        if not name or not target:
            continue
        pkg = grouped[name.lower()]
        pkg["current"].add(s.get("current_version", "?"))
        pkg["vulns"].add(s.get("vulnerability_id", "?"))
        if pkg["target"] is None or version_key(target) > version_key(pkg["target"]):
            pkg["target"] = target

    no_fix = []
    for v in vulnerabilities:
        name = v.get("package_name", "?")
        fixed = grouped[name.lower()]["vulns"] if name.lower() in grouped else ()
        if v.get("id") not in fixed:
            no_fix.append(v)

    if not grouped and not no_fix:
        print("[security-check] ✅ No vulnerabilities found by pysentry.")
        return 0

    if grouped:
        w = max(len("Package"), *(len(n) for n in grouped)) + 2
        print("\n[security-check] ⚠️  Updates recommended by pysentry:\n")
        print(f"  {'Package':<{w}}{'Current':<14}{'Target':<14}Vulnerabilities")
        print(f"  {'-' * (w + 43)}")
        for name in sorted(grouped):
            pkg = grouped[name]
            current = ", ".join(sorted(pkg["current"], key=version_key))
            print(f"  {name:<{w}}{current:<14}{pkg['target']:<14}{len(pkg['vulns'])}")

        pins = " ".join(f'"{n}=={grouped[n]["target"]}"' for n in sorted(grouped))
        print(f"\n  Suggested command:\n    uv add {pins}\n")

    if no_fix:
        print("[security-check] ❗ Vulnerabilities without a suggested fix:\n")
        for v in no_fix:
            package = f"{v.get('package_name', '?')} {v.get('installed_version', '?')}"
            severity = v.get("severity", "unknown severity")
            print(f"  {package}: {v.get('id', '?')} ({severity})")
        print()

    return 1 if strict else 0


if __name__ == "__main__":
    sys.exit(main())
