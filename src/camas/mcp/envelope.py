# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import dataclasses
import sys
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.completion import failed
from ..core.matrix import expand_matrix
from ..core.render import group_display_name, strip_ansi
from ..core.traversal import flatten_leaves, reporting_units
from ..v0.completion import Errored, Finished, Skipped, Stopped
from ..v0.task import Pipe, Task
from . import wire

if TYPE_CHECKING:
	from collections.abc import Sequence
	from pathlib import Path

	from ..core.completion import RunResult, TaskResult
	from ..v0.completion import Completion
	from ..v0.task import OutputKind, TaskNode


def agent_envelopes(
	node: TaskNode, result: RunResult, report_paths: tuple[Path | None, ...] = ()
) -> tuple[wire.AgentEnvelope, ...]:
	return tuple(map(envelope_of, failures(node, result, report_paths)))


def has_failure_without_agent_format(node: TaskNode, result: RunResult) -> bool:
	return any(
		not failure.stdout_is_piped
		and failure.stage.task.agent_format is None
		and not isinstance(failure.stage.result.completion, Errored)
		for failure in failures(node, result)
	)


def has_truncation_agent_format_can_change(
	node: TaskNode,
	result: RunResult,
	report_paths: tuple[Path | None, ...],
	envelopes: tuple[wire.AgentEnvelope, ...],
) -> bool:
	"""`envelopes` must be the run's `agent_envelopes`."""
	return any(
		envelope.truncated
		and (not failure.stdout_is_piped or envelope.log == str(failure.stage.report_path))
		for failure, envelope in zip(failures(node, result, report_paths), envelopes, strict=True)
	)


class Failure(NamedTuple):
	name: str
	exit_code: int
	stage: RanLeaf
	stdout_is_piped: bool = False


def failures(
	node: TaskNode, result: RunResult, report_paths: tuple[Path | None, ...] = ()
) -> tuple[Failure, ...]:
	return tuple(
		failure for unit in ran_units(node, result, report_paths) for failure in unit_failures(unit)
	)


def unit_failures(unit: Ran) -> tuple[Failure, ...]:
	match unit:
		case RanLeaf(result=result):
			return (
				(Failure(result.name, result.completion.returncode, unit),)
				if failed(result)
				else ()
			)
		case RanPipe(name=name, stages=stages):
			return pipe_failures(name, stages)
		case _:
			assert_never(unit)


def pipe_failures(name: str, stages: tuple[RanLeaf, ...]) -> tuple[Failure, ...]:
	exit_code = next(
		(stage.result.completion.returncode for stage in reversed(stages) if failed(stage.result)),
		None,
	)
	if exit_code is None:
		return ()
	return (
		*(
			()
			if isinstance(stages[-1].result.completion, Skipped)
			else (Failure(name, exit_code, stages[-1]),)
		),
		*(
			Failure(
				stage.result.name, stage.result.completion.returncode, stage, stdout_is_piped=True
			)
			for stage in stages[:-1]
			if failed(stage.result)
		),
	)


class RanLeaf(NamedTuple):
	task: Task
	result: TaskResult
	report_path: Path | None


class RanPipe(NamedTuple):
	name: str
	stages: tuple[RanLeaf, ...]


Ran: TypeAlias = RanLeaf | RanPipe


def ran_units(
	node: TaskNode, result: RunResult, report_paths: tuple[Path | None, ...] = ()
) -> tuple[Ran, ...]:
	expanded = expand_matrix(node)
	ran = tuple(
		RanLeaf(info.task, task_result, report_path)
		for info, task_result, report_path in zip(
			flatten_leaves(expanded),
			result.results,
			report_paths or (None,) * len(result.results),
			strict=True,
		)
	)
	units = reporting_units(expanded)
	return tuple(
		ran_unit(unit, ran[start:end])
		for unit, (start, end) in zip(
			units,
			pairwise(accumulate(map(leaf_count, units), initial=0)),
			strict=True,
		)
	)


def ran_unit(unit: Task | Pipe, stages: tuple[RanLeaf, ...]) -> Ran:
	match unit:
		case Task():
			return stages[0]
		case Pipe(name=name, tasks=tasks):
			return RanPipe(name if name is not None else group_display_name(tasks, " | "), stages)
		case _:
			assert_never(unit)


def leaf_count(unit: Task | Pipe) -> int:
	match unit:
		case Task():
			return 1
		case Pipe(tasks=tasks):
			return len(tasks)
		case _:
			assert_never(unit)


def envelope_of(failure: Failure) -> wire.AgentEnvelope:
	stage = failure.stage
	return to_agent_envelope(
		dataclasses.replace(stage.task, agent_format=None)
		if failure.stdout_is_piped and stage.report_path is None
		else stage.task,
		stage.result,
		report_path=stage.report_path,
	).model_copy(update={"name": failure.name, "exit_code": failure.exit_code})


def to_agent_envelope(
	task: Task, result: TaskResult, *, tail: int = 50, report_path: Path | None = None
) -> wire.AgentEnvelope:
	fmt = task.agent_format
	document = own_document(task, result, report_path)
	if fmt is None or document is None:
		plain = tail_of(
			plain_lines(result.completion),
			tail,
			fmt.limit
			if fmt is not None and (fmt.kind != "raw" or report_path is not None)
			else None,
		)
		return wire.AgentEnvelope(
			name=result.name,
			exit_code=result.completion.returncode,
			output_kind="raw",
			payload=plain.text,
			truncated=plain.truncated,
		)
	over_limit = len(document) > fmt.limit
	return wire.AgentEnvelope(
		name=result.name,
		exit_code=result.completion.returncode,
		output_kind=fmt.kind,
		payload=over_limit_pointer(fmt.kind, fmt.limit, report_path) if over_limit else document,
		truncated=over_limit,
		log=str(report_path) if report_path is not None else None,
	)


def own_document(task: Task, result: TaskResult, report_path: Path | None) -> str | None:
	if task.agent_format is None or not isinstance(result.completion, Finished):
		return None
	if report_path is not None:
		return report_text(report_path) or None
	return None if task.agent_format.kind == "raw" else "\n".join(plain_lines(result.completion))


def report_text(report_path: Path) -> str:
	try:
		return report_path.read_text(encoding="utf-8-sig", errors="replace")
	except OSError:
		return ""


def plain_lines(completion: Completion) -> tuple[str, ...]:
	match completion:
		case Finished(output=output) | Stopped(output=output):
			return decode(output)
		case Skipped():
			return ()
		case Errored(message=message):
			return (message,)
		case _:
			assert_never(completion)


def over_limit_pointer(kind: OutputKind, limit: int, report_path: Path | None) -> str:
	if report_path is not None:
		return (
			f"{kind} payload exceeds the {limit}-character limit — a truncated structured "
			f"document would be invalid; read the full file directly: {report_path}"
		)
	return (
		f"{kind} payload exceeds the {limit}-character limit — a truncated structured document "
		"would be invalid, so it was omitted. Raise this task's agent_format limit=, or switch "
		'it to path mode (agent_format=("... {report}", kind)) so the full output lives in a '
		"file instead of this response; see camas_docs."
	)


class Tail(NamedTuple):
	text: str
	truncated: bool


def tail_of(lines: Sequence[str], count: int, chars: int | None) -> Tail:
	r"""
	>>> tail_of(("a", "b", "c"), 2, None)
	Tail(text='b\nc', truncated=True)
	>>> tail_of(("one", "two"), 2, 5), tail_of(("one", "two"), 2, 7)
	(Tail(text='e\ntwo', truncated=True), Tail(text='one\ntwo', truncated=False))
	"""
	text = "\n".join(lines[-count:])
	kept = text if chars is None else text[max(len(text) - chars, 0) :]
	return Tail(kept, truncated=len(lines) > count or len(kept) < len(text))


def decode(output: Sequence[bytes]) -> tuple[str, ...]:
	return tuple(strip_ansi(b.decode("utf-8", errors="replace")).rstrip("\n") for b in output)
