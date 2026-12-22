# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, NamedTuple

from ..core.execution import run
from ..core.gate import with_agent_format, without_agent_format
from ..core.leaf_log import explains_failure, write_logs
from ..core.timings import ensure_camas_dir
from ..main.argv import apply_passthrough
from .run_dirs import run_dir_for

if TYPE_CHECKING:
	from pathlib import Path

	from ..core.completion import RunResult
	from ..core.timings import CacheKey
	from ..v0.task import TaskNode


class LoggedRun(NamedTuple):
	node: TaskNode
	result: RunResult
	logs: tuple[Path | None, ...]
	report_paths: tuple[Path | None, ...] = ()

	@property
	def failure_logs(self) -> tuple[Path | None, ...]:
		return tuple(
			log if explains else None
			for log, explains in zip(
				self.logs, explains_failure(self.node, self.result), strict=True
			)
		)


def planned_for_agent(node: TaskNode, args: tuple[str, ...] = ()) -> TaskNode:
	return passed_through(with_agent_format(node, None).node, args)


def passed_through(node: TaskNode, args: tuple[str, ...]) -> TaskNode:
	return apply_passthrough(node, args) if args else node


async def run_for_agent(
	node: TaskNode,
	camas_dir: Path,
	label: str,
	*,
	args: tuple[str, ...] = (),
	jobs: int | None,
	base: Path,
	leaf_color: bool,
	identities: tuple[CacheKey, ...] | None,
) -> LoggedRun:
	with run_dir_for(camas_dir, label) as run_dir:
		formatted = with_agent_format(node, run_dir)
		ran = passed_through(formatted.node, args)
		result = await run(
			ran,
			jobs=jobs,
			interactive=False,
			base=base,
			leaf_color=leaf_color,
			identities=identities,
			whole_agent_only_pipes=True,
		)
		return LoggedRun(ran, result, logs_in(run_dir, camas_dir, result), formatted.report_paths)


async def run_plain(
	node: TaskNode,
	camas_dir: Path,
	label: str,
	*,
	jobs: int | None = None,
	base: Path,
	leaf_color: bool,
	identities: tuple[CacheKey, ...] | None = None,
	stdin: int | None = None,
) -> LoggedRun:
	plain = without_agent_format(node)
	with run_dir_for(camas_dir, label) as run_dir:
		result = await run(
			plain,
			jobs=jobs,
			interactive=False,
			base=base,
			leaf_color=leaf_color,
			identities=identities,
			stdin=stdin,
		)
		return LoggedRun(plain, result, logs_in(run_dir, camas_dir, result))


def logs_in(run_dir: Path, camas_dir: Path, result: RunResult) -> tuple[Path | None, ...]:
	"""The run may have deleted `camas_dir`, and with it the file that keeps it out of git."""
	with suppress(OSError):
		ensure_camas_dir(camas_dir)
	return write_logs(run_dir, result)
