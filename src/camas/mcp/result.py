# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shlex
import sys
from typing import TYPE_CHECKING, Literal

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.gate import decision_of
from ..core.matrix import expand_matrix
from ..core.scope import scope_warning_messages
from ..core.traversal import flatten_leaves
from ..main.check import (
	INSTALL_HINT,
	CheckerErr,
	CheckerNotFound,
	CheckerOk,
	format_checker_output,
	format_minimal_trace,
	pep723_run_cli_warning,
	run_typecheck,
	unresolved_dispatch_warnings,
	unsatisfiable_declaration_warnings,
)
from ..main.command import placeholder_warnings
from ..main.github_matrix import (
	NO_TASKS,
	Axes,
	Emission,
	Jobs,
	ShapeName,
	Variants,
	resolve_emission,
	to_json_object,
)
from ..main.state import LoadErr, LoadOk
from ..v0.completion import Errored, Finished, Skipped, Stopped
from . import wire
from .envelope import Decoded, agent_envelopes, decode

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	from ..core.completion import RunResult, TaskResult
	from ..core.gate import GateOutcome
	from ..main.state import TasksState
	from ..v0.completion import Completion
	from ..v0.task import Task, TaskNode

Verbosity = Literal["summary", "failures", "full"]


def to_run_response(
	node: TaskNode, result: RunResult, *, verbosity: Verbosity = "failures", tail: int = 50
) -> wire.RunResponse:
	leaves = tuple(info.task for info in flatten_leaves(expand_matrix(node)))
	reports = tuple(
		report(task, tr, verbosity=verbosity, tail=tail)
		for task, tr in zip(leaves, result.results, strict=True)
	)
	completions = tuple(tr.completion for tr in result.results)
	passed = sum(1 for c in completions if isinstance(c, Finished) and c.returncode == 0)
	skipped = sum(1 for c in completions if isinstance(c, Skipped))
	return wire.RunResponse(
		returncode=result.returncode,
		elapsed=result.elapsed,
		passed=passed,
		failed=len(completions) - passed - skipped,
		skipped=skipped,
		interrupt_count=result.interrupt_count,
		leaves=reports,
		truncated=any(report.truncated for report in reports),
	)


def to_plan_response(node: TaskNode) -> wire.RunResponse:
	leaves = tuple(
		wire.LeafReport(
			name=info.task.name if info.task.name is not None else command_of(info.task),
			command=command_of(info.task),
			cwd=str(info.task.cwd) if info.task.cwd is not None else None,
			completion=wire.Planned(),
		)
		for info in flatten_leaves(expand_matrix(node))
	)
	return wire.RunResponse(
		returncode=0,
		elapsed=0.0,
		passed=0,
		failed=0,
		skipped=0,
		planned=len(leaves),
		interrupt_count=0,
		leaves=leaves,
	)


def to_github_matrix_response(
	name: str,
	node: TaskNode,
	tasks: Mapping[str, TaskNode] = NO_TASKS,
	shape: ShapeName = "auto",
) -> wire.GithubMatrixResponse:
	emission = resolve_emission(node, tasks, shape)
	return wire.GithubMatrixResponse(
		task=name,
		shape=emitted_shape(emission),
		matrix=to_json_object(emission),
		job_command=job_command(emission),
	)


def emitted_shape(emission: Emission) -> Literal["axes", "variants", "tasks"]:
	match emission:
		case Axes():
			return "axes"
		case Variants():
			return "variants"
		case Jobs():
			return "tasks"
		case _:
			assert_never(emission)


def job_command(emission: Emission) -> str:
	match emission:
		case Axes(axes=axes):
			pins = " ".join(f"--{a} ${{{{ matrix.{a} }}}}" for a in axes)
			return f"camas <task> {pins}"
		case Variants(cells=cells):
			pins = " ".join(f"--{k} ${{{{ matrix.{k} }}}}" for k in cells[0])
			return f"camas <task> {pins}"
		case Jobs():
			return "camas ${{ matrix.task }}"
		case _:
			assert_never(emission)


def to_check_response(state: TasksState) -> wire.CheckResponse:
	match state:
		case LoadErr(source=source, exception=exception):
			trace = format_minimal_trace(exception, source)
			checker = (
				format_checker_output(run_typecheck(source), after_trace=True)
				if source.suffix == ".py"
				else ""
			)
			return wire.CheckResponse(
				status="load_error", source=str(source), diagnostics=trace + checker
			)
		case LoadOk(tasks=tasks, source=source, naming_warnings=naming_warnings, commands=commands):
			warnings = (
				scope_warning_messages(tasks.values())
				+ unresolved_dispatch_warnings(tasks, commands)
				+ unsatisfiable_declaration_warnings(tasks)
				+ naming_warnings
				+ placeholder_warnings(commands)
				+ pep723_run_cli_warning(source)
			)
			if source is None:
				return wire.CheckResponse(status="no_tasks", warnings=warnings)
			if source.suffix != ".py":
				return wire.CheckResponse(
					status="ok",
					source=str(source),
					task_count=len(tasks),
					command_count=len(commands),
					warnings=warnings,
				)
			return typecheck_response(source, len(tasks), warnings, command_count=len(commands))
		case _:
			assert_never(state)


def typecheck_response(
	source: Path, task_count: int, warnings: tuple[str, ...] = (), *, command_count: int = 0
) -> wire.CheckResponse:
	result = run_typecheck(source)
	match result:
		case CheckerOk(name=name):
			return wire.CheckResponse(
				status="ok",
				source=str(source),
				task_count=task_count,
				command_count=command_count,
				checker=name,
				warnings=warnings,
			)
		case CheckerErr(name=name, output=output):
			return wire.CheckResponse(
				status="type_error",
				source=str(source),
				task_count=task_count,
				command_count=command_count,
				checker=name,
				diagnostics=output,
				warnings=warnings,
			)
		case CheckerNotFound():
			return wire.CheckResponse(
				status="no_checker",
				source=str(source),
				task_count=task_count,
				command_count=command_count,
				diagnostics=INSTALL_HINT,
				warnings=warnings,
			)
		case _:
			assert_never(result)


def command_of(task: Task) -> str:
	return task.cmd if isinstance(task.cmd, str) else shlex.join(task.cmd)


def report(task: Task, result: TaskResult, *, verbosity: Verbosity, tail: int) -> wire.LeafReport:
	comp: Completion = result.completion
	include = verbosity == "full" or (verbosity == "failures" and comp.returncode != 0)
	match comp:
		case Finished(returncode=rc, elapsed=el, output=out):
			decoded = decode(out, tail) if include else Decoded([], truncated=False)
			completion: wire.Completion = wire.Finished(
				returncode=rc, elapsed=el, output=decoded.lines
			)
		case Stopped(returncode=rc, elapsed=el, output=out):
			decoded = decode(out, tail) if include else Decoded([], truncated=False)
			completion = wire.Stopped(returncode=rc, elapsed=el, output=decoded.lines)
		case Skipped(returncode=rc, blocked_by=bb):
			decoded = Decoded([], truncated=False)
			completion = wire.Skipped(returncode=rc, blocked_by=bb)
		case Errored(returncode=rc, message=message):
			decoded = Decoded([], truncated=False)
			completion = wire.Errored(returncode=rc, message=message)
		case _:
			assert_never(comp)
	return wire.LeafReport(
		name=result.name,
		command=command_of(task),
		cwd=str(task.cwd) if task.cwd is not None else None,
		completion=completion,
		truncated=decoded.truncated,
	)


def to_gate_response(
	outcome: GateOutcome, budget: wire.BudgetReport | None, rerun: wire.GateRerun
) -> wire.GateResponse:
	diagnostics = (
		agent_envelopes(outcome.node, outcome.result, outcome.report_paths)
		if outcome.residual_class == "needs_reasoning"
		and outcome.node is not None
		and outcome.result is not None
		else None
	)
	return wire.GateResponse(
		decision=decision_of(outcome.residual_class),
		residual_class=outcome.residual_class,
		diagnostics=diagnostics,
		budget=budget,
		nothing_ran=outcome.nothing_ran,
		rerun=rerun,
	)
