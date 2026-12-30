# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import dataclasses
import os
import shlex
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeAlias

from ..v0.task import Group, Pipe, Task, rebuilt
from .budget import BudgetRun, NothingToRun, plan_under, resolve_budget
from .execution import run
from .hook_event import STALE_TEMP_MAX_AGE_S
from .leaf_log import write_failure_logs
from .matrix import expand_matrix
from .scope import coverage_message, only_scoped
from .task import task_label
from .timings import observed

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Callable, Mapping

	from ..v0.task import TaskNode
	from .budget import BudgetSummary
	from .changed import ChangedPath
	from .completion import RunResult
	from .timings import CacheKey, Observed, TaskTiming


ResidualClass: TypeAlias = Literal["green", "needs_reasoning"]
Decision: TypeAlias = Literal["continue", "block"]

REPORT_TOKEN: Final = "{report}"

REPORT_DIR_PREFIX: Final = "camas-report-"


class GateOutcome(NamedTuple):
	residual_class: ResidualClass
	node: TaskNode | None
	result: RunResult | None
	budget: BudgetSummary | None
	nothing_ran: str | None = None
	report_paths: tuple[Path | None, ...] = ()
	logs: tuple[Path | None, ...] = ()


def decision_of(residual_class: ResidualClass) -> Decision:
	"""
	>>> decision_of("green"), decision_of("needs_reasoning")
	('continue', 'block')
	"""
	match residual_class:
		case "green":
			return "continue"
		case "needs_reasoning":
			return "block"
		case _:
			assert_never(residual_class)


class FormattedNode(NamedTuple):
	node: TaskNode
	report_paths: tuple[Path | None, ...]


def _allocate_report_path(report_dir: Path) -> Path:
	fd, raw_path = tempfile.mkstemp(dir=report_dir, suffix=".report")
	os.close(fd)
	return Path(raw_path)


def _append_args(
	cmd: str | tuple[str, ...], args: str, report_path: Path | None
) -> str | tuple[str, ...]:
	match cmd:
		case str():
			substituted = (
				args
				if report_path is None
				else args.replace(REPORT_TOKEN, shlex.quote(str(report_path)))
			)
			return f"{cmd} {substituted}"
		case tuple():
			tokens = shlex.split(args)
			return (
				*cmd,
				*(
					tokens
					if report_path is None
					else (tok.replace(REPORT_TOKEN, str(report_path)) for tok in tokens)
				),
			)
		case _:
			assert_never(cmd)


def with_agent_format(node: TaskNode, report_dir: Path | None) -> FormattedNode:
	"""With no `report_dir`, `{report}` stays literal.

	>>> from camas.v0.task import AgentFormat
	>>> import tempfile
	>>> directory = tempfile.TemporaryDirectory(); tmp = Path(directory.name)
	>>> with_agent_format(Task("ruff check .", agent_format=AgentFormat("--output-format sarif", "sarif")), tmp).node.cmd
	'ruff check . --output-format sarif'
	>>> with_agent_format(Task("ruff check ."), tmp).node.cmd
	'ruff check .'
	>>> fmt = with_agent_format(Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit")), tmp)
	>>> "{report}" in fmt.node.cmd
	False
	>>> fmt.report_paths[0].parent == tmp
	True
	>>> with_agent_format(Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit")), None)[0].cmd
	'pytest --junitxml {report}'
	>>> directory.cleanup()
	"""
	match node:
		case Task():
			if node.agent_format is None or not node.agent_format.args:
				return FormattedNode(node, (None,))
			args = node.agent_format.args
			report_path = (
				_allocate_report_path(report_dir)
				if report_dir is not None and REPORT_TOKEN in args
				else None
			)
			return FormattedNode(
				dataclasses.replace(node, cmd=_append_args(node.cmd, args, report_path)),
				(report_path,),
			)
		case Group() as group:
			formatted = tuple(with_agent_format(c, report_dir) for c in group.tasks)
			return FormattedNode(
				rebuilt(group, *(f.node for f in formatted)),
				tuple(p for f in formatted for p in f.report_paths),
			)
		case _:
			assert_never(node)


def named_as_written(keying: Observed) -> TaskNode | None:
	"""
	>>> keying = observed(None, Task("ruff check {paths}", paths="."), ("a.py",))
	>>> scoped = named_as_written(keying)
	>>> scoped.name, scoped.cmd
	('ruff check {paths}', 'ruff check a.py')
	"""
	original_for: Final = keying.original_for()
	return (
		None
		if keying.node is None
		else with_leaf_names(keying.node, lambda leaf: task_label(original_for.get(id(leaf), leaf)))
	)


def with_leaf_names(node: TaskNode, name_of: Callable[[Task], str]) -> TaskNode:
	return map_leaves(node, lambda leaf: dataclasses.replace(leaf, name=name_of(leaf)))


def without_agent_format(node: TaskNode) -> TaskNode:
	return map_leaves(node, lambda leaf: dataclasses.replace(leaf, agent_format=None))


def map_leaves(node: TaskNode, changed: Callable[[Task], Task]) -> TaskNode:
	match node:
		case Task():
			return changed(node)
		case Group() as group:
			return rebuilt(group, *(map_leaves(child, changed) for child in group.tasks))
		case _:
			assert_never(node)


def strip_agent_only_pipes(node: TaskNode) -> TaskNode:
	"""
	>>> strip_agent_only_pipes(Pipe("cargo clippy", "clippy-sarif", agent_only=True)).tasks[0].cmd
	'cargo clippy'
	>>> strip_agent_only_pipes(Pipe("a", "b")).tasks[0].cmd
	'a'
	"""
	match node:
		case Pipe(tasks=stages, agent_only=True):
			return rebuilt(node, stages[0], agent_only=False)
		case Group() as group:
			children = tuple(strip_agent_only_pipes(c) for c in group.tasks)
			return (
				group
				if all(new is old for new, old in zip(children, group.tasks, strict=True))
				else rebuilt(group, *children)
			)
		case _:
			return node


def uses_path_mode(node: TaskNode) -> bool:
	"""
	>>> from camas.v0.task import AgentFormat
	>>> uses_path_mode(Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit")))
	True
	>>> uses_path_mode(Task("ruff check .", agent_format=AgentFormat("--out sarif", "sarif")))
	False
	"""
	match node:
		case Task():
			return node.agent_format is not None and REPORT_TOKEN in node.agent_format.args
		case Group() as group:
			return any(uses_path_mode(c) for c in group.tasks)
		case _:
			assert_never(node)


def failure_logs(
	report_dir: Path | None, node: TaskNode, checks: RunResult
) -> tuple[Path | None, ...]:
	try:
		return write_failure_logs(report_dir or new_report_dir(), node, checks)
	except OSError:
		return ()


def new_report_dir() -> Path:
	prune_stale_report_dirs()
	return Path(tempfile.mkdtemp(prefix=REPORT_DIR_PREFIX))


def _rmtree_if_stale(path: Path, cutoff: float) -> None:
	try:
		if path.is_dir() and path.stat().st_mtime < cutoff:
			shutil.rmtree(path, ignore_errors=True)
	except OSError:  # pragma: no cover
		pass


def prune_stale_report_dirs(max_age_s: float = STALE_TEMP_MAX_AGE_S) -> None:
	base = Path(tempfile.gettempdir())
	cutoff = time.time() - max_age_s
	for stale in base.glob(f"{REPORT_DIR_PREFIX}*"):
		_rmtree_if_stale(stale, cutoff)


async def settle(
	fix: TaskNode | None,
	changed: tuple[ChangedPath, ...],
	*,
	camas_dir: Path | None,
	jobs: int | None = None,
	base: Path | None = None,
	leaf_color: bool = True,
	only_scoped_fixes: bool = False,
) -> RunResult | None:
	if fix is None:
		return None
	expanded: Final = expand_matrix(strip_agent_only_pipes(fix))
	eligible: Final = only_scoped(expanded) if only_scoped_fixes else expanded
	if eligible is None:
		return None
	keying: Final = observed(camas_dir, eligible, changed)
	node: Final = named_as_written(keying)
	if node is None:
		return None
	result: Final = await run(
		node,
		jobs=jobs,
		base=base,
		interactive=False,
		leaf_color=leaf_color,
		identities=keying.identities,
	)
	keying.record(result)
	return result


async def run_gate(
	node: TaskNode,
	changed: tuple[ChangedPath, ...],
	*,
	under: float | None = None,
	jobs: int | None = None,
	base: Path | None = None,
	timings: Mapping[CacheKey, TaskTiming] | None = None,
	leaf_color: bool = True,
) -> GateOutcome:
	expanded = expand_matrix(node)
	final_keying: Observed
	summary: BudgetSummary | None
	if under is None:
		final_keying, summary = observed(None, expanded, changed), None
		if final_keying.node is None:
			return GateOutcome("green", None, None, None, coverage_message(changed))
	else:
		outcome: Final = resolve_budget(
			plan_under(expanded, under, timings or {}, changed), None, changed
		)
		match outcome:
			case NothingToRun(summary=census, cause=cause):
				return GateOutcome("green", None, None, census, cause)
			case BudgetRun(keying=keying, summary=census):
				final_keying, summary = keying, census
			case _:
				assert_never(outcome)
	scoped = named_as_written(final_keying)
	assert scoped is not None
	report_dir: Final = new_report_dir() if uses_path_mode(scoped) else None
	formatted = with_agent_format(scoped, report_dir)
	checks = await run(
		formatted.node,
		jobs=jobs,
		base=base,
		interactive=False,
		leaf_color=leaf_color,
		identities=final_keying.identities,
		whole_agent_only_pipes=True,
	)
	residual: ResidualClass = "needs_reasoning" if checks.returncode != 0 else "green"
	return GateOutcome(
		residual,
		formatted.node,
		checks,
		summary,
		report_paths=formatted.report_paths,
		logs=(failure_logs(report_dir, formatted.node, checks) if checks.returncode != 0 else ()),
	)
