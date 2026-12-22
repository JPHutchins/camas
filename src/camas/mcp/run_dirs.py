# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shutil
import time
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Final

from ..core.gate import new_report_dir
from ..core.leaf_log import slug
from ..core.timings import ensure_camas_dir

if TYPE_CHECKING:
	from collections.abc import Generator
	from pathlib import Path

RUNNING_MARKER: Final = ".running"
RUNNING_MAX_AGE_S: Final = 24 * 3600.0


@contextmanager
def run_dir_for(camas_dir: Path, task: str) -> Generator[Path]:
	run_dir: Final = usable_run_dir(camas_dir, task)
	try:
		yield run_dir
	except BaseException:
		shutil.rmtree(run_dir, ignore_errors=True)
		raise
	with suppress(OSError):
		(run_dir / RUNNING_MARKER).unlink(missing_ok=True)


def usable_run_dir(camas_dir: Path, task: str) -> Path:
	try:
		run_dir: Final = create_run_log_dir(camas_dir, task)
		(run_dir / RUNNING_MARKER).touch()
	except OSError:
		return new_report_dir()
	return run_dir


def in_progress(run_dir: Path) -> bool:
	try:
		started: Final = (run_dir / RUNNING_MARKER).stat().st_mtime
	except OSError:
		return False
	return time.time() - started < RUNNING_MAX_AGE_S


def create_run_log_dir(camas_dir: Path, task: str) -> Path:
	ensure_camas_dir(camas_dir)
	task_dir = camas_dir / "runs" / slug(task)
	task_dir.mkdir(parents=True, exist_ok=True)
	run_dir = claim_run_dir(
		task_dir, 1 + max((int(d.name) for d in numbered_dirs(task_dir)), default=0)
	)
	prune_run_dirs(task_dir, run_dir)
	return run_dir


def claim_run_dir(task_dir: Path, number: int) -> Path:
	run_dir: Final = task_dir / str(number)
	try:
		run_dir.mkdir()
	except FileExistsError:
		return claim_run_dir(task_dir, number + 1)
	return run_dir


def numbered_dirs(task_dir: Path) -> tuple[Path, ...]:
	return tuple(d for d in task_dir.iterdir() if d.is_dir() and d.name.isdecimal())


def _run_dir_recency(d: Path) -> tuple[int, int]:
	try:
		mtime_ns = d.stat().st_mtime_ns
	except OSError:  # pragma: no cover
		mtime_ns = 0
	return (mtime_ns, int(d.name))


RUN_LOG_KEEP: Final = 10


def prune_run_dirs(task_dir: Path, keep: Path, *, keep_n: int = RUN_LOG_KEEP) -> tuple[Path, ...]:
	others = sorted(
		(d for d in numbered_dirs(task_dir) if d != keep),
		key=_run_dir_recency,
		reverse=True,
	)
	stale = tuple(d for d in others[keep_n - 1 :] if not in_progress(d))
	for d in stale:
		shutil.rmtree(d, ignore_errors=True)
	return stale
