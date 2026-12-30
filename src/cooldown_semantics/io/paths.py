"""Locate the extracted artifact root for entry points and installed scripts.

The package can be used in two ways: imported from the artifact's own ``src``
directory, or installed into an environment. The artifact root is resolved in
this order:

1. an explicit argument (``--root`` / ``--results-dir``);
2. the ``COOLDOWN_ARTIFACT_ROOT`` environment variable;
3. the current working directory, when it contains ``results/`` and ``tests/``;
4. the package location, which is the artifact's ``src`` tree in the
   source-checkout case.
"""
from __future__ import annotations

import os
from pathlib import Path


def locate_artifact_root(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    env = os.environ.get("COOLDOWN_ARTIFACT_ROOT")
    if env:
        return Path(env).resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "results").is_dir() and (cwd / "tests").is_dir():
        return cwd
    return Path(__file__).resolve().parents[3]


def locate_results_dir(explicit: str | Path | None = None) -> Path:
    if explicit is not None:
        return Path(explicit).resolve()
    root = locate_artifact_root()
    return root / "results"
