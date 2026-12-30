#!/usr/bin/env python3
"""Verify the archive integrity manifest (``MANIFEST.sha256``).

The manifest lists one ``<sha256>  <relative path>`` line per distributed file.
Exit status: 0 = every listed file matches and no unlisted file is present,
1 = mismatch, 2 = the manifest is absent.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Local build, environment and cache artifacts of the reviewer's machine are not
# distributed files and are ignored by the unlisted-file check.
IGNORED_NAMES = {".DS_Store"}
IGNORED_DIRS = {"__pycache__", "build", ".venv", "venv", ".git", ".pytest_cache"}
IGNORED_SUFFIXES = (".pyc", ".pyo", ".egg-info", ".npy", ".npz")


def _entries(manifest: Path) -> list[tuple[str, str]]:
    entries = []
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, _, rel = line.partition("  ")
        entries.append((digest, rel))
    return entries


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="artifact root directory")
    parser.add_argument("--manifest", type=Path, default=None,
                        help="manifest path (default: MANIFEST.sha256 under the root)")
    args = parser.parse_args(argv)

    manifest = args.manifest or args.root / "MANIFEST.sha256"
    if not manifest.is_file():
        print(f"NOT RUN: manifest '{manifest}' not found.", file=sys.stderr)
        return 2

    entries = _entries(manifest)
    listed = {rel for _digest, rel in entries}
    missing, changed = [], []
    for digest, rel in entries:
        path = args.root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            changed.append(rel)
    extra = []
    for path in sorted(args.root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(args.root).as_posix()
        if rel == "MANIFEST.sha256" or path.name in IGNORED_NAMES:
            continue
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in path.relative_to(args.root).parts):
            continue
        if rel.endswith(IGNORED_SUFFIXES):
            continue
        if rel not in listed:
            extra.append(rel)

    print(f"manifest entries: {len(entries)}; verified: {len(entries) - len(missing) - len(changed)}; "
          f"missing: {len(missing)}; changed: {len(changed)}; unlisted: {len(extra)}")
    for rel in missing[:10]:
        print("  missing", rel)
    for rel in changed[:10]:
        print("  changed", rel)
    for rel in extra[:10]:
        print("  unlisted", rel)
    if missing or changed or extra:
        print("MANIFEST CHECK: FAIL")
        return 1
    print("MANIFEST CHECK: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
