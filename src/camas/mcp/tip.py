# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.completion import failed
from ..v0.completion import Finished
from .envelope import (
	KILLED,
	has_failure_without_agent_format,
	has_truncation_agent_format_can_change,
)

if TYPE_CHECKING:
	from pathlib import Path

	from ..core.completion import RunResult
	from ..v0.task import TaskNode
	from .wire import AgentEnvelope


def agent_format_tip(
	node: TaskNode,
	result: RunResult,
	report_paths: tuple[Path | None, ...],
	diagnostics: tuple[AgentEnvelope, ...] | None,
) -> tuple[str, ...]:
	return killed_hints(result) + improve_loop_nudge(
		any_truncated=diagnostics is not None
		and has_truncation_agent_format_can_change(node, result, report_paths, diagnostics),
		any_failing_without_agent_format=has_failure_without_agent_format(node, result),
	)


def killed_hints(result: RunResult) -> tuple[str, ...]:
	return tuple(
		f"{seen}, perhaps because memory ran out. If so, a lower `jobs` may help parallel tasks."
		for code, seen in KILLED.items()
		if any(
			isinstance(done := leaf.completion, Finished) and done.returncode == code
			for leaf in result.results
		)
	)


def fix_note(unsatisfiable: str | None, settled: RunResult | None) -> str | None:
	"""
	>>> fix_note(None, None) is None
	True
	"""
	failures = tuple(
		f"{result.name} exited {result.completion.returncode}"
		for result in (settled.results if settled is not None else ())
		if failed(result)
	)
	notes = (
		*(
			(f"The fix (Config.agent.fix) could not run in full — {unsatisfiable}.",)
			if unsatisfiable is not None
			else ()
		),
		*(
			(
				f"The fix (Config.agent.fix) failed before the checks ran — {', '.join(failures)} —"
				" so some of its fixes may not have applied; camas_gate settles it again.",
			)
			if failures
			else ()
		),
	)
	return "\n".join(notes) or None


def improve_loop_nudge(
	*, any_truncated: bool, any_failing_without_agent_format: bool
) -> tuple[str, ...]:
	if not (any_truncated or any_failing_without_agent_format):
		return ()
	gaps = (
		*(
			(
				"output was truncated (raw past its tail, or a structured payload past "
				"agent_format's limit=) — see the file/log referenced above for the rest",
			)
			if any_truncated
			else ()
		),
		*(
			("a failing leaf has no agent_format, so its output is unstructured raw text",)
			if any_failing_without_agent_format
			else ()
		),
	)
	return (
		"Tip: "
		+ "; and ".join(gaps)
		+ ". This is a tasks.py gap, not a bug — add/adjust that leaf's agent_format=(args, kind) "
		"(limit= for a verbose format, or a {report} placeholder in args for a tool that writes its "
		"report to a file) so failures carry full, structured diagnostics next time; see camas_docs, "
		"then validate with camas_check.",
	)
