"""A hung test must fail by name, with its stack in the log, instead of
stalling the run (`faulthandler_*` in pyproject.toml). Two Seed + publish runs
on 2026-12-15 hung in pytest until the 60-minute job limit, and the log did
not say which test was running."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

_HUNG_SUITE = """
import time


def test_fine():
    pass


def test_stuck():
    time.sleep(3600)
"""


def test_hung_test_fails_by_name_under_xdist(tmp_path, pytestconfig):
    assert float(pytestconfig.getini("faulthandler_timeout")) > 0

    (tmp_path / "test_hung_case.py").write_text(_HUNG_SUITE)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_")}
    # The repo's own config, with only the limit shortened.
    run = subprocess.run(
        [
            sys.executable, "-m", "pytest", "test_hung_case.py",
            "-c", str(REPO_ROOT / "pyproject.toml"), "--rootdir", str(tmp_path),
            "-n", "2", "-q", "-p", "no:cacheprovider", "-o", "faulthandler_timeout=2",
        ],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    tail = (run.stdout + run.stderr)[-4000:]
    assert run.returncode == 1, tail
    assert "crashed while running 'test_hung_case.py::test_stuck'" in run.stdout, tail
    assert "1 failed, 1 passed" in run.stdout, tail
    assert "in test_stuck\n" in run.stderr, tail
