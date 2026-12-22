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

from ..core.checkout import counterpart, has_own_work
from ..main.parser import parse_duration
from .scaffold import AGENT_TEMPLATES
from .wire import GateRequest, GateResponse

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Iterable, Mapping

	from .route import Callers
	from .wire import AgentEnvelope

GateCall: TypeAlias = Callable[[Path, GateRequest], Awaitable[types.CallToolResult]]
"""Makes one camas_gate call for the project in one checkout."""

FIXERS: Final = frozenset(Path(agent).stem for _, agent in AGENT_TEMPLATES)
"""These gate their own work."""


class PreToolUse(BaseModel):
	event: Literal["PreToolUse"]
	cwd: Path
	call: str


class SubagentStop(BaseModel):
	event: Literal["SubagentStop"]
	cwd: Path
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
		*(
			residual_in(work, under, gate)
			for work in await asyncio.to_thread(work_of, base, stop.cwd, stop.transcript)
		)
	)
	red: Final = "\n\n".join(residual for residual in residuals if residual is not None)
	return Block(reason=red) if red else None


class Work(NamedTuple):
	"""What a subagent did in one checkout: these files, or everything there when none are named."""

	project: Path
	files: tuple[str, ...] = ()


def work_of(base: Path, cwd: Path, transcript: Path) -> tuple[Work, ...]:
	own: Final = counterpart(base, cwd)
	whole: Final = (Work(own),) if own is not None and own != base and has_own_work(own) else ()
	edited: Final = tuple(
		path for file in edited_files(transcript) if (path := cwd / file).is_file()
	)
	projects: Final = {
		directory: counterpart(base, directory)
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


def edited_files(transcript: Path) -> tuple[str, ...]:
	try:
		with transcript.open(encoding="utf-8", errors="replace") as lines:
			return tuple(dict.fromkeys(file for line in lines for file in edits_in(line)))
	except OSError:
		return ()


def edits_in(line: str) -> tuple[str, ...]:
	try:
		blocks: Final = AssistantLine.model_validate_json(line).message.content
	except ValidationError:
		return ()
	return tuple(file for block in blocks if (file := edited_file(block)) is not None)


def edited_file(block: object) -> str | None:
	try:
		return FileEdit.model_validate(block).input.file
	except ValidationError:
		return None


class EditInput(BaseModel):
	file: str = Field(validation_alias=AliasChoices("file_path", "notebook_path"))


class FileEdit(BaseModel):
	type: Literal["tool_use"]
	name: Literal["Edit", "Write", "MultiEdit", "NotebookEdit"]
	input: EditInput


class AssistantMessage(BaseModel):
	content: tuple[object, ...]


class AssistantLine(BaseModel):
	type: Literal["assistant"]
	message: AssistantMessage


async def residual_in(work: Work, under: float, gate: GateCall) -> str | None:
	"""The residual as the agent reads it, or None when the gate is green or could not run."""
	try:
		result: Final = await gate(work.project, GateRequest(paths=list(work.files), under=under))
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
			return "\n".join(
				(
					f"camas: the gate is red in {work.project}",
					"",
					*residual_lines(verdict.diagnostics or ()),
				)
			)
		case _:
			assert_never(verdict.decision)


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
