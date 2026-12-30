# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import dataclasses
import sys
from functools import partial
from typing import TYPE_CHECKING, Final, NamedTuple, TypeAlias

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.completion import failed
from ..core.matrix import expand_matrix
from ..core.render import group_display_name, strip_ansi
from ..core.traversal import flatten_leaves, reporting_units, unit_bounds
from ..v0.completion import Errored, Finished, Skipped, Stopped
from ..v0.task import Pipe, Task
from . import wire
from .limit import fitted, json_chars
from .reports import read_report, short_list

if TYPE_CHECKING:
	from collections.abc import Callable, Mapping, Sequence
	from pathlib import Path

	from ..core.completion import RunResult, TaskResult
	from ..v0.completion import Completion
	from ..v0.task import AgentFormat, OutputKind, TaskNode
	from .reports import Report


TAIL_LINES: Final = 50
KILLED: Final[Mapping[int, str]] = {
	-9: "Exit -9: SIGKILL ended a task",
	137: "Exit 137 usually means that SIGKILL ended a task",
}


def agent_envelopes(
	node: TaskNode,
	result: RunResult,
	report_paths: tuple[Path | None, ...] = (),
	logs: tuple[Path | None, ...] = (),
	*,
	tail: int | None = TAIL_LINES,
	longest: int | None = None,
) -> tuple[wire.AgentEnvelope, ...]:
	return tuple(
		envelope if longest is None else cut_envelope(failure, envelope, longest)
		for failure in failures(node, result, report_paths, logs)
		for envelope in (envelope_of(failure, tail),)
	)


def has_failure_without_agent_format(node: TaskNode, result: RunResult) -> bool:
	return any(
		not failure.stdout_is_piped
		and failure.stage.task.agent_format is None
		and not isinstance(failure.stage.result.completion, Errored)
		and failure.exit_code not in KILLED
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
		and failure.exit_code not in KILLED
		and (not failure.stdout_is_piped or envelope.log == str(failure.stage.report_path))
		and envelope_of(failure, TAIL_LINES).truncated
		and not lacks_promised_document(failure.stage)
		for failure, envelope in zip(failures(node, result, report_paths), envelopes, strict=True)
	)


def lacks_promised_document(leaf: RanLeaf) -> bool:
	fmt = leaf.task.agent_format
	if fmt is None or not promises_document(fmt.kind, leaf.report_path):
		return False
	document = own_document(leaf.task, leaf.result, leaf.report_path)
	if document is None or not document.strip():
		return True
	match fmt.kind:
		case "sarif" | "junit":
			return read_report(fmt.kind, document) is None
		case "rdjson" | "lsp" | "tap" | "raw":
			return False
		case _:
			assert_never(fmt.kind)


class Failure(NamedTuple):
	name: str
	exit_code: int
	stage: RanLeaf
	stdout_is_piped: bool = False


def failures(
	node: TaskNode,
	result: RunResult,
	report_paths: tuple[Path | None, ...] = (),
	logs: tuple[Path | None, ...] = (),
) -> tuple[Failure, ...]:
	return tuple(
		failure
		for unit in ran_units(node, result, report_paths, logs)
		for failure in unit_failures(unit)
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
				stage.result.name,
				stage.result.completion.returncode,
				stage
				if stage.report_path is not None
				else stage._replace(task=dataclasses.replace(stage.task, agent_format=None)),
				stdout_is_piped=True,
			)
			for stage in stages[:-1]
			if failed(stage.result)
		),
	)


class RanLeaf(NamedTuple):
	task: Task
	result: TaskResult
	report_path: Path | None
	log: Path | None


class RanPipe(NamedTuple):
	name: str
	stages: tuple[RanLeaf, ...]


Ran: TypeAlias = RanLeaf | RanPipe


def ran_units(
	node: TaskNode,
	result: RunResult,
	report_paths: tuple[Path | None, ...] = (),
	logs: tuple[Path | None, ...] = (),
) -> tuple[Ran, ...]:
	expanded = expand_matrix(node)
	ran = tuple(
		RanLeaf(info.task, task_result, report_path, log)
		for info, task_result, report_path, log in zip(
			flatten_leaves(expanded),
			result.results,
			report_paths or (None,) * len(result.results),
			logs or (None,) * len(result.results),
			strict=True,
		)
	)
	units = reporting_units(expanded)
	return tuple(
		ran_unit(unit, ran[start:end])
		for unit, (start, end) in zip(units, unit_bounds(units), strict=True)
	)


def ran_unit(unit: Task | Pipe, stages: tuple[RanLeaf, ...]) -> Ran:
	match unit:
		case Task():
			return stages[0]
		case Pipe(name=name, tasks=tasks):
			return RanPipe(name if name is not None else group_display_name(tasks, " | "), stages)
		case _:
			assert_never(unit)


def envelope_of(failure: Failure, tail: int | None) -> wire.AgentEnvelope:
	return to_agent_envelope(
		failure.stage.task,
		failure.stage.result,
		tail=tail,
		report_path=failure.stage.report_path,
		log=failure.stage.log,
	).model_copy(update={"name": failure.name, "exit_code": failure.exit_code})


def cut_envelope(
	failure: Failure, envelope: wire.AgentEnvelope, longest: int
) -> wire.AgentEnvelope:
	fits = json_chars(envelope.payload) <= longest
	note = f"{truncation_note(failure.stage.log)}\n"
	return envelope.model_copy(
		update={
			"output_kind": envelope.output_kind if fits else "raw",
			"payload": envelope.payload
			if fits
			else fitted(excerpt(failure, envelope), longest, len(envelope.payload)),
			"truncated": envelope.truncated or not fits,
			"output": envelope.output
			if envelope.output is None
			or json_chars(envelope.output) <= max(longest, json_chars(note))
			else note
			+ fitted(last(envelope.output), longest - json_chars(note), len(envelope.output)),
		}
	)


def excerpt(failure: Failure, envelope: wire.AgentEnvelope) -> Callable[[int], str]:
	task, result, report_path, _ = failure.stage
	document = own_document(task, result, report_path)
	if task.agent_format is None or document is None:
		return last(envelope.payload)
	report = read_report(task.agent_format.kind, document)
	if report is not None:
		return partial(short_list, report)
	if task.agent_format.kind == "raw" and document.strip():
		return last(document)
	return last(envelope.payload) if envelope.output_kind == "raw" else lambda n: document[:n]


def last(text: str) -> Callable[[int], str]:
	return lambda chars: text[max(len(text) - chars, 0) :]


def to_agent_envelope(
	task: Task,
	result: TaskResult,
	*,
	tail: int | None = TAIL_LINES,
	report_path: Path | None = None,
	log: Path | None = None,
) -> wire.AgentEnvelope:
	"""`tail=None` keeps plain output whole."""
	fmt = task.agent_format
	limit = fmt.limit if fmt is not None and promises_document(fmt.kind, report_path) else None
	plain = plain_envelope(result, plain_lines(result.completion), tail, limit, log)
	document = own_document(task, result, report_path)
	if fmt is None or document is None or not document.strip():
		return plain
	match fmt.kind:
		case "sarif" | "junit":
			report = read_report(fmt.kind, document)
			if report is not None:
				return report_envelope(result, fmt, report, tail, report_path=report_path, log=log)
			return (
				plain
				if report_path is None
				else plain_envelope(
					result, document.splitlines(), tail, limit, report_path
				).model_copy(
					update={
						"output": noted_tail(plain_lines(result.completion), tail, fmt.limit, log)
					}
				)
			)
		case "rdjson" | "lsp" | "tap" | "raw":
			return verbatim_envelope(
				plain,
				fmt,
				document,
				report_path or log,
				noted_tail(plain_lines(result.completion), tail, fmt.limit, log)
				if report_path is not None
				else None,
			)
		case _:
			assert_never(fmt.kind)


def promises_document(kind: OutputKind, report_path: Path | None) -> bool:
	return kind != "raw" or report_path is not None


def plain_envelope(
	result: TaskResult,
	lines: Sequence[str],
	tail: int | None,
	limit: int | None,
	log: Path | None,
) -> wire.AgentEnvelope:
	kept = tail_of(lines, tail, limit)
	return wire.AgentEnvelope(
		name=result.name,
		exit_code=result.completion.returncode,
		output_kind="raw",
		payload=kept.text,
		truncated=kept.truncated,
		log=path_text(log),
	)


def report_envelope(
	result: TaskResult,
	fmt: AgentFormat,
	report: Report,
	tail: int | None,
	*,
	report_path: Path | None,
	log: Path | None,
) -> wire.AgentEnvelope:
	over_limit = len(report.document) > fmt.limit
	return wire.AgentEnvelope(
		name=result.name,
		exit_code=result.completion.returncode,
		output_kind="raw" if over_limit else fmt.kind,
		payload=short_list(report, fmt.limit) if over_limit else report.document,
		truncated=over_limit,
		output=noted_tail(
			tuple(report.around.strip().splitlines())
			if report_path is None
			else ()
			if report.failures
			else plain_lines(result.completion),
			tail,
			fmt.limit,
			log,
		),
		log=path_text(report_path or log),
	)


def noted_tail(
	lines: tuple[str, ...], tail: int | None, limit: int, log: Path | None
) -> str | None:
	kept = tail_of(lines, tail, limit)
	return (
		"\n".join(
			(
				*((truncation_note(log),) if kept.truncated else ()),
				kept.text,
			)
		)
		if kept.text.strip()
		else None
	)


def truncation_note(log: Path | None) -> str:
	"""
	>>> truncation_note(None)
	'… earlier output truncated'
	"""
	return "… earlier output truncated" + (f"; full output: {log}" if log is not None else "")


def verbatim_envelope(
	plain: wire.AgentEnvelope,
	fmt: AgentFormat,
	document: str,
	file: Path | None,
	output: str | None,
) -> wire.AgentEnvelope:
	over_limit = len(document) > fmt.limit
	if over_limit and file is None:
		return plain
	return plain.model_copy(
		update={
			"output_kind": fmt.kind,
			"payload": over_limit_pointer(fmt.kind, fmt.limit, file) if over_limit else document,
			"truncated": over_limit,
			"output": output,
			"log": path_text(file),
		}
	)


def over_limit_pointer(kind: OutputKind, limit: int, file: Path | None) -> str:
	return (
		f"{kind} payload exceeds the {limit}-character limit — a truncated structured "
		f"document would be invalid; read the full file directly: {file}"
	)


def path_text(path: Path | None) -> str | None:
	return str(path) if path is not None else None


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


class Tail(NamedTuple):
	text: str
	truncated: bool


def tail_of(lines: Sequence[str], count: int | None, chars: int | None) -> Tail:
	r"""
	>>> tail_of(("a", "b", "c"), 2, None)
	Tail(text='b\nc', truncated=True)
	>>> tail_of(("one", "two"), 2, 5), tail_of(("one", "two"), 2, 7)
	(Tail(text='e\ntwo', truncated=True), Tail(text='one\ntwo', truncated=False))
	"""
	if count is None:
		return Tail("\n".join(lines), truncated=False)
	text = "\n".join(lines[-count:])
	kept = text if chars is None else text[max(len(text) - chars, 0) :]
	return Tail(kept, truncated=len(lines) > count or len(kept) < len(text))


def decode(output: Sequence[bytes]) -> tuple[str, ...]:
	return tuple(strip_ansi(b.decode("utf-8", errors="replace")).rstrip("\n") for b in output)
