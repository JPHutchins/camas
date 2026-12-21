# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, TypeAlias

from mcp import types
from pydantic import BaseModel, Field

from ..core.checkout import counterpart
from .forward import Broke, Launch, NeverStarted, Replied, broke_message, forward, tool_error
from .scaffold import MCP_JSON_PATH, SERVER_NAME

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Mapping

ROOT: Final = "root"
ROOT_SCHEMA: Final[Mapping[str, str]] = {
	"type": "string",
	"description": "Checkout to act on: a path in any git worktree of this project's repository. "
	"Omit for your own checkout.",
}
TOOL_USE_ID: Final = "claudecode/toolUseId"
MAX_CALLERS: Final = 1000
CHECKOUT_STARTUP_TIMEOUT_S: Final = 300.0
"""Long enough for the first `uv run` in a new worktree to build its environment."""


@dataclass(frozen=True, slots=True)
class Here:
	pass


@dataclass(frozen=True, slots=True)
class Elsewhere:
	project: Path


@dataclass(frozen=True, slots=True)
class Refused:
	message: str


Destination: TypeAlias = Here | Elsewhere | Refused


@dataclass(slots=True)
class Callers:
	"""The directory each announced tool call comes from, until that call arrives."""

	directories: dict[str, Path] = field(default_factory=dict[str, Path])

	def note(self, call: str, directory: Path) -> None:
		self.directories[call] = directory
		if len(self.directories) > MAX_CALLERS:
			del self.directories[next(iter(self.directories))]

	def take(self, meta: types.RequestParams.Meta | None) -> Path | None:
		match (meta.model_extra or {}).get(TOOL_USE_ID) if meta is not None else None:
			case str(call):
				return self.directories.pop(call, None)
			case _:
				return None


async def destination(
	base: Path, arguments: Mapping[str, object], caller: Path | None
) -> Destination:
	"""Where a call goes. `base` is resolved, and a relative root starts at the caller's directory."""
	if ROOT not in arguments:
		return (
			Here()
			if caller is None or caller == base
			else await asyncio.to_thread(callers_checkout, base, caller)
		)
	root: Final = arguments[ROOT]
	return (
		await asyncio.to_thread(named_checkout, base, (caller or base) / root)
		if isinstance(root, str)
		else Refused(f"root must be a string, a path to a checkout, not {root!r}")
	)


def callers_checkout(base: Path, caller: Path) -> Here | Elsewhere:
	project: Final = base if caller.resolve() == base else counterpart(base, caller)
	return Here() if project is None else at(base, project)


def named_checkout(base: Path, root: Path) -> Destination:
	if not root.exists():
		return Refused(f"root {root} does not exist. {expected_root(base)}")
	project: Final = base if root.resolve() == base else counterpart(base, root)
	return (
		Refused(f"root {root} is not in a checkout of this repository. {expected_root(base)}")
		if project is None
		else at(base, project)
	)


def expected_root(base: Path) -> str:
	return f"It must be a path in a git worktree of the repository at {base}."


def at(base: Path, project: Path) -> Here | Elsewhere:
	return Here() if project == base else Elsewhere(project)


async def answer_elsewhere(
	base: Path, project: Path, name: str, arguments: dict[str, Any]
) -> types.CallToolResult:
	"""The project's own server, started in that checkout, makes the call. This server never does:
	its answer would be about its own checkout.
	"""
	launch: Final = project_launch(base, project)
	if launch is None:
		return tool_error(
			f"{base / MCP_JSON_PATH} has no {SERVER_NAME!r} server that camas can start, so "
			f"{name} cannot run in {project}. Nothing ran.\n"
			f"Run `camas mcp init` in {base} to write that entry, or run `camas` in a shell in "
			f"{project}."
		)
	reply: Final = await forward(launch, name, arguments)
	match reply:
		case Replied(result=result):
			return result.model_copy(
				update={
					"content": [
						*result.content,
						types.TextContent(type="text", text=f"Checkout: {project}"),
					]
				}
			)
		case NeverStarted(reason=reason):
			return tool_error(
				f"camas did not start in {project}: {reason}. {name} did not run.\n"
				"Run `camas` in a shell in that checkout."
			)
		case Broke(reason=reason):
			return tool_error(f"{broke_message(name, reason)}\nCheckout: {project}")
		case _:
			assert_never(reply)


class ServerEntry(BaseModel):
	command: str = Field(min_length=1)
	args: tuple[str, ...] = ()
	env: dict[str, str] = Field(default_factory=dict)


class McpJson(BaseModel):
	servers: dict[str, object] = Field(alias="mcpServers")


def project_launch(base: Path, project: Path) -> Launch | None:
	"""How `base`'s `.mcp.json` starts camas, applied to `project`."""
	try:
		entry: Final = ServerEntry.model_validate(
			McpJson.model_validate_json(
				(base / MCP_JSON_PATH).read_text(encoding="utf-8")
			).servers.get(SERVER_NAME)
		)
	except (OSError, ValueError):
		return None
	variables: Final = {**os.environ, "CLAUDE_PROJECT_DIR": str(project)}
	return structured(
		Launch(
			expanded(entry.command, variables),
			tuple(expanded(arg, variables) for arg in entry.args),
			project,
			project,
			env={key: expanded(value, variables) for key, value in entry.env.items()},
			startup_timeout_s=CHECKOUT_STARTUP_TIMEOUT_S,
		)
	)


def structured(launch: Launch) -> Launch:
	return launch._replace(args=tuple(arg for arg in launch.args if arg != "--plain"))


_VARIABLE_RE: Final = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")


def expanded(value: str, variables: Mapping[str, str]) -> str:
	"""`value` with the variables Claude Code expands in `.mcp.json`; an unset one stays.

	>>> expanded("${HOME}/bin/${TOOL:-camas} ${UNSET}", {"HOME": "/home/me"})
	'/home/me/bin/camas ${UNSET}'
	"""
	return _VARIABLE_RE.sub(
		lambda found: variables.get(found[1], found[0] if found[2] is None else found[2]), value
	)


def with_root(input_schema: dict[str, Any]) -> dict[str, Any]:
	"""
	>>> list(with_root({"type": "object", "properties": {"task": {}}})["properties"])
	['task', 'root']
	"""
	return {**input_schema, "properties": {**input_schema["properties"], ROOT: ROOT_SCHEMA}}


def without_root(arguments: Mapping[str, Any]) -> dict[str, Any]:
	return {key: value for key, value in arguments.items() if key != ROOT}
