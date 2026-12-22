# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
import sys
from contextlib import suppress
from typing import TYPE_CHECKING

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.completion import Errored, Finished, Skipped, Stopped
from .completion import failed
from .matrix import expand_matrix
from .render import strip_ansi
from .traversal import reporting_units, unit_bounds

if TYPE_CHECKING:
	from collections.abc import Sequence
	from pathlib import Path

	from ..v0.task import TaskNode
	from .completion import RunResult, TaskResult


def write_logs(run_dir: Path, result: RunResult) -> tuple[Path | None, ...]:
	with suppress(OSError):
		run_dir.mkdir(parents=True, exist_ok=True)
	return tuple(write_leaf_log(run_dir, i, leaf) for i, leaf in enumerate(result.results))


def write_leaf_log(run_dir: Path, index: int, leaf: TaskResult) -> Path | None:
	match leaf.completion:
		case Finished(output=output) | Stopped(output=output):
			if not output:
				return None
			return written(run_dir / f"{index:03d}_{slug(leaf.name)}.log", decode_log(output))
		case Skipped() | Errored():
			return None
		case _:
			assert_never(leaf.completion)


def written(path: Path, text: str) -> Path | None:
	try:
		path.write_text(text, encoding="utf-8")
	except OSError:
		return None
	return path


def write_failure_logs(run_dir: Path, node: TaskNode, result: RunResult) -> tuple[Path | None, ...]:
	return tuple(
		write_leaf_log(run_dir, i, leaf) if explains else None
		for i, (leaf, explains) in enumerate(
			zip(result.results, explains_failure(node, result), strict=True)
		)
	)


def explains_failure(node: TaskNode, result: RunResult) -> tuple[bool, ...]:
	"""A failed pipe's output is its last stage's, even when that stage passed.

	>>> from camas import Parallel, Pipe
	>>> from camas.core.completion import RunResult, TaskResult
	>>> passed, bad = (TaskResult("x", Finished(code, 0.1, ())) for code in (0, 1))
	>>> node = Parallel("a", Pipe("b", "c", "d"), Pipe("e", "f"))
	>>> explains_failure(node, RunResult(1, (passed, passed, bad, passed, passed, passed), 0.1))
	(False, False, True, True, False, False)
	"""
	return tuple(
		explains
		for start, end in unit_bounds(reporting_units(expand_matrix(node)))
		for explains in explaining_stages(result.results[start:end])
	)


def explaining_stages(stages: tuple[TaskResult, ...]) -> tuple[bool, ...]:
	return (*map(failed, stages[:-1]), any(map(failed, stages)))


def slug(name: str) -> str:
	return re.sub(r"[^A-Za-z0-9._-]+", "_", name)[:80]


def decode_log(output: Sequence[bytes]) -> str:
	return strip_ansi("".join(chunk.decode("utf-8", errors="replace") for chunk in output))
