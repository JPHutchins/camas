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
	from ..v0.task import OutputKind, TaskNode


def agent_envelopes(
	node: TaskNode, result: RunResult, report_paths: tuple[Path | None, ...] = ()
) -> tuple[wire.AgentEnvelope, ...]:
	return tuple(
		envelope
		for unit in ran_units(node, result, report_paths)
		for envelope in unit_envelopes(unit)
	)


def unit_envelopes(unit: Ran) -> tuple[wire.AgentEnvelope, ...]:
	match unit:
		case RanLeaf(task=task, result=result, report_path=report_path):
			return (
				(to_agent_envelope(task, result, report_path=report_path),)
				if failed(result)
				else ()
			)
		case RanPipe(name=name, stages=stages):
			return pipe_envelopes(name, stages)
		case _:
			assert_never(unit)


def pipe_envelopes(name: str, stages: tuple[RanLeaf, ...]) -> tuple[wire.AgentEnvelope, ...]:
	exit_code = next(
		(stage.result.completion.returncode for stage in reversed(stages) if failed(stage.result)),
		None,
	)
	if exit_code is None:
		return ()
	return (
		*pipe_envelope(name, exit_code, stages[-1]),
		*(upstream_envelope(stage) for stage in stages[:-1] if failed(stage.result)),
	)


def pipe_envelope(name: str, exit_code: int, last: RanLeaf) -> tuple[wire.AgentEnvelope, ...]:
	if isinstance(last.result.completion, Skipped):
		return ()
	return (
		to_agent_envelope(last.task, last.result, report_path=last.report_path).model_copy(
			update={"name": name, "exit_code": exit_code}
		),
	)


def upstream_envelope(stage: RanLeaf) -> wire.AgentEnvelope:
	return (
		to_agent_envelope(stage.task, stage.result, report_path=stage.report_path)
		if stage.report_path is not None and stage.report_path.is_file()
		else to_agent_envelope(dataclasses.replace(stage.task, agent_format=None), stage.result)
	)


def has_failing_leaf_without_agent_format(node: TaskNode, result: RunResult) -> bool:
	return any(fails_without_agent_format(unit) for unit in ran_units(node, result))


def fails_without_agent_format(unit: Ran) -> bool:
	match unit:
		case RanLeaf(task=task, result=result):
			return failed(result) and task.agent_format is None
		case RanPipe(stages=stages):
			return (
				any(failed(stage.result) for stage in stages)
				and not isinstance(stages[-1].result.completion, Skipped)
				and stages[-1].task.agent_format is None
			)
		case _:
			assert_never(unit)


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
			pairwise(accumulate(map(len, map(flatten_leaves, units)), initial=0)),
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


def to_agent_envelope(
	task: Task, result: TaskResult, *, tail: int = 50, report_path: Path | None = None
) -> wire.AgentEnvelope:
	comp = result.completion
	fmt = task.agent_format
	kind = fmt.kind if fmt is not None else "raw"
	report_payload = (
		report_path.read_text(encoding="utf-8", errors="replace")
		if report_path is not None and report_path.is_file()
		else ""
	)
	used_report = bool(report_payload) and isinstance(comp, Finished)
	if used_report:
		payload, truncated = report_payload, False
	else:
		match comp:
			case Finished(output=output) | Stopped(output=output):
				decoded = decode(output, tail if kind == "raw" else None)
			case Skipped():
				decoded = Decoded([], truncated=False)
			case Errored(message=message):
				decoded = Decoded([message], truncated=False)
			case _:
				assert_never(comp)
		payload, truncated = "\n".join(decoded.lines), decoded.truncated
	log = str(report_path) if report_path is not None else None
	if fmt is not None and len(payload) > fmt.limit and (kind != "raw" or used_report):
		return wire.AgentEnvelope(
			name=result.name,
			exit_code=comp.returncode,
			output_kind=kind,
			payload=over_limit_pointer(kind, fmt.limit, report_path if used_report else None),
			truncated=True,
			log=log,
		)
	return wire.AgentEnvelope(
		name=result.name,
		exit_code=comp.returncode,
		output_kind=kind,
		payload=payload,
		truncated=truncated,
		log=log,
	)


class Decoded(NamedTuple):
	lines: list[str]
	truncated: bool


def decode(output: Sequence[bytes], tail: int | None) -> Decoded:
	lines = [strip_ansi(b.decode("utf-8", errors="replace")).rstrip("\n") for b in output]
	if tail is not None and len(lines) > tail:
		return Decoded(lines[-tail:], truncated=True)
	return Decoded(lines, truncated=False)
