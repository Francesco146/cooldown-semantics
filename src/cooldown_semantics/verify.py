#!/usr/bin/env python3
"""Dataset-free quick verification of the artifact.

Runs the synthetic kernel/metric suites, independent-oracle checks, aggregate
audits of the distributed evidence, and the expected-aggregate regression check.
Each check is a separate process with isolated logs. Prints PASS / FAIL / NOT RUN,
then a paper-facing summary derived from the distributed results.

Exit status: 0 = all checks passed, 1 = discrepancy, 2 = NOT RUN.

The artifact root is taken from ``--root``, then ``COOLDOWN_ARTIFACT_ROOT``, then
the current directory when it looks like an artifact root, then the package
location (the source-tree case).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from cooldown_semantics.io.paths import locate_artifact_root


def _checks(tmp_dir: Path, root: Path):
    py = sys.executable

    def at(*parts: str) -> str:
        return str(root.joinpath(*parts))

    return [
        ("input contract and frozen-layout wiring", [py, at("tests", "integration", "test_input_contract.py")]),
        ("synthetic eventizer checks", [py, at("tests", "unit", "test_events.py")]),
        ("alarm-change classification", [py, at("tests", "unit", "test_alarm_changes.py")]),
        ("metric layer vs oracle", [py, at("tests", "unit", "test_metrics.py")]),
        ("policy-aware calibration sweep vs harness", [py, at("tests", "unit", "test_calibration_sweep.py")]),
        ("TR kernel vs apply_policy", [py, at("tests", "unit", "test_tr_census.py")]),
        ("coalescing kernel validation", [py, at("tests", "unit", "test_coal_census.py")]),
        ("independent masking oracles", [py, at("tests", "unit", "test_independent_oracles.py")]),
        ("baseline score generator tests", [py, at("tests", "unit", "test_baseline_scores.py")]),
        ("strict-credit coverage-preserving regression", [py, at("tests", "regression", "test_sweep_episode_matching.py")]),
        ("crossed/equal-threshold and low-duty aggregates", [py, at("tests", "regression", "verify_crossed_aggregates.py")]),
        ("learned-detector aggregates", [py, at("tests", "regression", "verify_learned_detector_aggregates.py")]),
        ("periodic-family validation", [py, at("experiments", "sensitivity", "validate_periodic_tr.py"),
                                        "--out", str(tmp_dir / "periodic_tr_validation.json")]),
        ("synthetic pipeline integration", [py, at("tests", "integration", "test_pipeline_synthetic.py")]),
        ("expected scientific aggregates", [py, at("tests", "regression", "test_expected_aggregates.py")]),
    ]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=None,
                        help="artifact root directory (default: current directory or package location)")
    parser.add_argument("--log-dir", type=Path, default=None,
                        help="optional directory to retain per-check logs (default: isolated temp, removed)")
    args = parser.parse_args(argv)

    root = locate_artifact_root(args.root)
    if not (root / "tests" / "unit").is_dir() or not (root / "results").is_dir():
        print(f"NOT RUN: '{root}' is not an artifact root (expected tests/ and results/). "
              "Run from the extracted artifact directory or pass --root DIR.", file=sys.stderr)
        return 2

    if args.log_dir is not None:
        args.log_dir.mkdir(parents=True, exist_ok=True)
        tmp_ctx = None
        tmp_dir = args.log_dir
    else:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="cooldown_verify_")
        tmp_dir = Path(tmp_ctx.name)

    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    src = root / "src"
    if src.is_dir():
        env["PYTHONPATH"] = str(src) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    passed = failed = not_run = 0
    logs = {}
    try:
        for index, (label, cmd) in enumerate(_checks(tmp_dir, root), 1):
            log_path = tmp_dir / f"check_{index:02d}.log"
            proc = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True)
            log_path.write_text(proc.stdout + proc.stderr, encoding="utf-8")
            if proc.returncode == 0:
                print(f"PASS     {label}")
                passed += 1
            elif proc.returncode == 2:
                print(f"NOT RUN  {label}")
                not_run += 1
                logs[label] = log_path
            else:
                print(f"FAIL     {label}")
                tail = (proc.stdout + proc.stderr).strip().splitlines()[-6:]
                for line in tail:
                    print(f"         {line}")
                failed += 1
                logs[label] = log_path
        print()
        from cooldown_semantics import summary as paper_summary
        print(paper_summary.render(paper_summary.derive(root / "results")))
        print()
        print("Full dataset reproduction: NOT RUN (requires authorized iTrust records and frozen score arrays; "
              "see docs/REPRODUCE.md)")
        print(f"checks: {passed} passed, {failed} failed, {not_run} not run")
        if args.log_dir is not None and logs:
            print("logs retained in", args.log_dir)
        if failed:
            print("SOME CHECKS FAILED")
            return 1
        if not_run:
            print("SOME CHECKS NOT RUN")
            return 2
        print("ALL DATASET-FREE CHECKS PASSED")
        return 0
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
