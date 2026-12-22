# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import sys
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Final, Literal, NamedTuple, TypeAlias

from mcp import types
from pydantic import AliasChoices, BaseModel, Field, TypeAdapter, ValidationError

from ..core.checkout import checkout_of, counterpart, has_own_work
from ..core.project import search_path
from ..main.parser import parse_duration
from .scaffold import AGENT_TEMPLATES
from .wire import GateRequest, GateResponse

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping, Sequence

	from .route import Callers
	from .wire import AgentEnvelope

GateCall: TypeAlias = Callable[[Path, GateRequest], Awaitable[types.CallToolResult]]
"""Makes one camas_gate call for the project in one checkout."""

FIXERS: Final = frozenset(Path(agent).stem for _, agent in AGENT_TEMPLATES)
"""These gate their own work."""


COULD_NOT_RUN: Final = frozenset({126, 127})
"""The exit codes a shell gives a command it can't execute or can't find."""


class PreToolUse(BaseModel):
	event: Literal["PreToolUse"]
	cwd: Path
	call: str


class SubagentStop(BaseModel):
	event: Literal["SubagentStop"]
	cwd: Path
	agent: str
	agent_type: str
	transcript: Path
	blocked: str
	under: str


HOOK_EVENT: Final[TypeAdapter[PreToolUse | SubagentStop]] = TypeAdapter(
	Annotated[PreToolUse | SubagentStop, Field(discriminator="event")]
)


class Block(BaseModel):
	decision: Literal["block"] = "block"
	reason: str


async def answer_hook(
	base: Path, arguments: Mapping[str, object], callers: Callers, gate: GateCall
) -> types.CallToolResult:
	"""A failure here is printed and answered like a green gate, so that it never traps an agent."""
	try:
		output = await hook_output(base, arguments, callers, gate)
	except Exception as e:
		print(f"camas mcp: the hook failed: {e!r}", file=sys.stderr)
		output = None
	return types.CallToolResult(
		content=[
			types.TextContent(
				type="text", text=output.model_dump_json() if output is not None else "{}"
			)
		]
	)


async def hook_output(
	base: Path, arguments: Mapping[str, object], callers: Callers, gate: GateCall
) -> Block | None:
	event: Final = parse_event(arguments)
	match event:
		case None:
			return None
		case PreToolUse(cwd=cwd, call=call):
			callers.note(call, cwd)
			return None
		case SubagentStop():
			return await stop_output(base, event, gate) if gates(event) else None
		case _:
			assert_never(event)


def parse_event(arguments: Mapping[str, object]) -> PreToolUse | SubagentStop | None:
	try:
		return HOOK_EVENT.validate_python(arguments)
	except ValidationError:
		return None


def gates(stop: SubagentStop) -> bool:
	"""Claude Code's internal agents have no type."""
	return bool(stop.agent_type) and stop.agent_type not in FIXERS and stop.blocked != "true"


async def stop_output(base: Path, stop: SubagentStop, gate: GateCall) -> Block | None:
	under: Final = parse_duration(stop.under)
	residuals: Final = await asyncio.gather(
		*(residual_in(work, under, gate) for work in await asyncio.to_thread(work_of, base, stop))
	)
	red: Final = "\n\n".join(residual for residual in residuals if residual is not None)
	return Block(reason=red) if red else None


class Work(NamedTuple):
	"""What a subagent did in one checkout: these files, or everything there when none are named."""

	project: Path
	files: tuple[str, ...] = ()


def work_of(base: Path, stop: SubagentStop) -> tuple[Work, ...]:
	own: Final = counterpart(base, stop.cwd) if in_own_worktree(stop) else None
	whole: Final = (Work(own),) if own is not None and has_own_work(own) else ()
	edited: Final = tuple(
		path for file in edited_files(stop.transcript) if (path := stop.cwd / file).is_file()
	)
	projects: Final = {
		directory: project_holding(base, directory)
		for directory in dict.fromkeys(file.parent for file in edited)
	}
	return (
		*whole,
		*(
			Work(project, tuple(str(file) for file in edited if projects[file.parent] == project))
			for project in dict.fromkeys(projects.values())
			if project is not None and Work(project) not in whole
		),
	)


def project_holding(base: Path, directory: Path) -> Path | None:
	return counterpart(base, directory) or (
		base if checkout_of(base) is None and base in search_path(directory.resolve()) else None
	)


def in_own_worktree(stop: SubagentStop) -> bool:
	"""Claude Code names an isolated subagent's worktree after it."""
	checkout: Final = checkout_of(stop.cwd)
	return checkout is not None and checkout.toplevel.name == f"agent-{stop.agent}"


def edited_files(transcript: Path) -> tuple[str, ...]:
	try:
		with transcript.open(encoding="utf-8", errors="replace") as lines:
			calls: Final = tuple(call for line in lines for call in calls_in(line))
	except OSError:
		return ()
	failed: Final = frozenset(call.tool_use_id for call in calls if isinstance(call, FailedCall))
	return tuple(
		dict.fromkeys(
			call.input.file
			for call in calls
			if isinstance(call, FileEdit) and call.id not in failed
		)
	)


def calls_in(line: str) -> tuple[FileEdit | FailedCall, ...]:
	try:
		parsed: Final = TRANSCRIPT_LINE.validate_json(line)
	except ValidationError:
		return ()
	call_type: Final = FileEdit if isinstance(parsed, AssistantLine) else FailedCall
	return tuple(
		call
		for block in parsed.message.content
		if (call := parsed_call(call_type, block)) is not None
	)


def parsed_call(
	call_type: type[FileEdit | FailedCall], block: object
) -> FileEdit | FailedCall | None:
	try:
		return call_type.model_validate(block)
	except ValidationError:
		return None


class EditInput(BaseModel):
	file: str = Field(validation_alias=AliasChoices("file_path", "notebook_path"))


class FileEdit(BaseModel):
	type: Literal["tool_use"]
	id: str
	name: Literal["Edit", "Write", "MultiEdit", "NotebookEdit"]
	input: EditInput


class FailedCall(BaseModel):
	type: Literal["tool_result"]
	tool_use_id: str
	is_error: Literal[True]


class Message(BaseModel):
	content: tuple[object, ...]


class AssistantLine(BaseModel):
	type: Literal["assistant"]
	message: Message


class UserLine(BaseModel):
	type: Literal["user"]
	message: Message


TRANSCRIPT_LINE: Final[TypeAdapter[AssistantLine | UserLine]] = TypeAdapter(
	Annotated[AssistantLine | UserLine, Field(discriminator="type")]
)


async def residual_in(work: Work, under: float, gate: GateCall) -> str | None:
	"""The residual as the agent reads it, or None when the gate is green or could not run."""
	try:
		result: Final = await gate(
			work.project,
			GateRequest(paths=list(work.files), under=under, only_scoped_fixes=bool(work.files)),
		)
		if result.isError:
			print(f"camas mcp: no gate in {work.project}: {text_of(result)}", file=sys.stderr)
			return None
		verdict: Final = GateResponse.model_validate(result.structuredContent)
	except Exception as e:
		print(f"camas mcp: no gate in {work.project}: {e!r}", file=sys.stderr)
		return None
	match verdict.decision:
		case "continue":
			return None
		case "block":
			residual: Final = "\n".join(residual_lines(verdict.diagnostics or ()))
			if only_missing_tools(verdict.diagnostics or ()):
				print(f"camas mcp: no gate in {work.project}: {residual}", file=sys.stderr)
				return None
			return f"camas: the gate is red in {work.project}\n\n{residual}"
		case _:
			assert_never(verdict.decision)


def only_missing_tools(diagnostics: Sequence[AgentEnvelope]) -> bool:
	return bool(diagnostics) and all(
		envelope.exit_code in COULD_NOT_RUN for envelope in diagnostics
	)


def text_of(result: types.CallToolResult) -> str:
	return "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))


def residual_lines(diagnostics: Iterable[AgentEnvelope]) -> tuple[str, ...]:
	return (
		"Residual (failing checks):",
		*(
			line
			for envelope in diagnostics
			for line in (
				f"  {envelope.name} (exit {envelope.exit_code}, {envelope.output_kind})",
				*(f"    {payload_line}" for payload_line in envelope.payload.splitlines()),
				*(("    … earlier output truncated",) if envelope.truncated else ()),
			)
		),
	)
