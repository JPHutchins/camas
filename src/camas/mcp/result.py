# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shlex
import sys
from functools import partial
from itertools import accumulate
from typing import TYPE_CHECKING, Literal

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.completion import failed
from ..core.gate import decision_of
from ..core.leaf_log import explains_failure
from ..core.matrix import expand_matrix
from ..core.render import render_tree_lines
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
	scoping_warnings,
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
from .envelope import TAIL_LINES, agent_envelopes, plain_lines, truncation_note
from .limit import ANSWER_CHARS, WARNINGS_CHARS, json_chars, link_chars, longest_finding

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
	node: TaskNode,
	result: RunResult,
	*,
	verbosity: Verbosity = "failures",
	full_tail: int | None = None,
	output_chars: int = sys.maxsize,
	report_paths: tuple[Path | None, ...] = (),
	logs: tuple[Path | None, ...] = (),
	budget: wire.BudgetReport | None = None,
) -> wire.RunResponse:
	leaves = tuple(info.task for info in flatten_leaves(expand_matrix(node)))
	completions = tuple(tr.completion for tr in result.results)
	passed = sum(1 for c in completions if isinstance(c, Finished) and c.returncode == 0)
	skipped = sum(1 for c in completions if isinstance(c, Skipped))
	tail = full_tail if verbosity == "full" else TAIL_LINES
	envelopes = partial(agent_envelopes, node, result, report_paths, logs, tail=tail)
	diagnostics = None if verbosity == "summary" else envelopes()
	response = wire.RunResponse(
		returncode=result.returncode,
		elapsed=result.elapsed,
		passed=passed,
		failed=len(completions) - passed - skipped,
		skipped=skipped,
		interrupt_count=result.interrupt_count,
		leaves=tuple(
			leaf_report(
				task,
				tr,
				log,
				output=noted_lines(tr.completion, full_tail, truncation_note(log), output_chars)
				if verbosity == "full" and not failed(tr)
				else (),
			)
			for task, tr, log in zip(
				leaves, result.results, logs or (None,) * len(leaves), strict=True
			)
		),
		diagnostics=diagnostics,
		truncated=any(envelope.truncated for envelope in diagnostics or ()),
		budget=budget,
	)
	size = (
		WARNINGS_CHARS
		+ json_chars(response.model_dump(mode="json"))
		+ sum(
			link_chars(leaf.name, leaf.log)
			for leaf, explains in zip(response.leaves, explains_failure(node, result), strict=True)
			if explains and leaf.log is not None
		)
	)
	if verbosity == "full" and tail and output_chars and size > ANSWER_CHARS:
		return to_run_response(
			node,
			result,
			verbosity="failures" if diagnostics else "full",
			full_tail=tail,
			output_chars=min(output_chars, ANSWER_CHARS) * 3 // 4,
			report_paths=report_paths,
			logs=logs,
			budget=budget,
		).model_copy(update={"truncated": True})
	longest = None if tail is None else longest_finding(diagnostics or (), size)
	if longest is None:
		return response
	return response.model_copy(
		update={"diagnostics": envelopes(longest=longest), "truncated": True}
	)


def to_plan_response(node: TaskNode, budget: wire.BudgetReport | None = None) -> wire.RunResponse:
	return wire.RunResponse(
		returncode=0,
		elapsed=0.0,
		passed=0,
		failed=0,
		skipped=0,
		planned=len(flatten_leaves(expand_matrix(node))),
		interrupt_count=0,
		leaves=(),
		tree="\n".join(
			line.replace("\n", "\\n")
			for line in render_tree_lines(node, show_cmd=True, env_values=False)
		),
		budget=budget,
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
		case LoadOk(
			tasks=tasks,
			source=source,
			config=config,
			naming_warnings=naming_warnings,
			commands=commands,
		):
			warnings = (
				scoping_warnings(tasks, config, source)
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


def leaf_report(
	task: Task, result: TaskResult, log: Path | None, *, output: tuple[str, ...]
) -> wire.LeafReport:
	return wire.LeafReport(
		name=result.name,
		command=command_of(task),
		cwd=str(task.cwd) if task.cwd is not None else None,
		completion=to_wire(result.completion, output),
		log=str(log) if log is not None else None,
	)


def noted_lines(completion: Completion, tail: int | None, note: str, chars: int) -> tuple[str, ...]:
	lines = plain_lines(completion)
	if tail is None or json_chars(lines) <= len(note):
		return lines
	kept = sum(
		cost <= chars
		for cost in accumulate(json_chars(line) + 3 for line in reversed(lines[-tail:]))
	)
	return lines if kept == len(lines) else (note, *lines[len(lines) - kept :])


def to_wire(completion: Completion, output: tuple[str, ...]) -> wire.Completion:
	match completion:
		case Finished(returncode=rc, elapsed=el):
			return wire.Finished(returncode=rc, elapsed=el, output=list(output))
		case Stopped(returncode=rc, elapsed=el):
			return wire.Stopped(returncode=rc, elapsed=el, output=list(output))
		case Skipped(returncode=rc, blocked_by=blocked_by):
			return wire.Skipped(returncode=rc, blocked_by=blocked_by)
		case Errored(returncode=rc, message=message):
			return wire.Errored(returncode=rc, message=message)
		case _:
			assert_never(completion)


def to_gate_response(
	outcome: GateOutcome,
	budget: wire.BudgetReport | None,
	rerun: wire.GateRerun | None,
	fix_note: str | None = None,
) -> wire.GateResponse:
	envelopes = (
		partial(agent_envelopes, outcome.node, outcome.result, outcome.report_paths, outcome.logs)
		if outcome.residual_class == "needs_reasoning"
		and outcome.node is not None
		and outcome.result is not None
		else None
	)
	response = wire.GateResponse(
		decision=decision_of(outcome.residual_class),
		residual_class=outcome.residual_class,
		diagnostics=envelopes() if envelopes is not None else None,
		budget=budget,
		nothing_ran=outcome.nothing_ran,
		fix_note=fix_note,
		rerun=rerun if outcome.residual_class == "needs_reasoning" else None,
	)
	longest = longest_finding(
		response.diagnostics or (), WARNINGS_CHARS + json_chars(response.model_dump(mode="json"))
	)
	if envelopes is None or longest is None:
		return response
	return response.model_copy(update={"diagnostics": envelopes(longest=longest)})
