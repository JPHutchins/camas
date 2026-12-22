# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Starting a project's own server in another checkout of its repository."""

from __future__ import annotations

import os
import re
import shutil
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Final, NamedTuple

from pydantic import BaseModel, Field

from ..core.checkout import checkout_of
from .forward import Launch
from .scaffold import MCP_JSON_PATH, SERVER_NAME

if TYPE_CHECKING:
	from collections.abc import Mapping

CHECKOUT_STARTUP_TIMEOUT_S: Final = 300.0
"""Long enough for the first `uv run` in a new worktree to build its environment."""


class Unstartable(NamedTuple):
	reason: str


class Move(NamedTuple):
	"""From a directory in this server's checkout to the same one in the other checkout."""

	ours: Path
	theirs: Path


def project_launch(base: Path, project: Path) -> Launch | Unstartable:
	"""How the `.mcp.json` entry behind a server of `base` starts one for `project`, its counterpart
	in another checkout.
	"""
	if not project.is_dir():
		return Unstartable("that checkout has no such directory.")
	moves: Final = moves_to_top(base, project)
	found: Final = next(
		((entry, move) for move in moves if (entry := server_entry(move.ours)) is not None), None
	)
	return (
		Unstartable(
			f"no {MCP_JSON_PATH} from {base} up to {moves[-1].ours} has a {SERVER_NAME!r} server "
			f"that camas can start.\nRun `camas mcp init` in {base} to write that entry, or run "
			f"`camas` in a shell in {project}."
		)
		if found is None
		else entry_launch(*found, checkout=moves[-1], project=project)
	)


def moves_to_top(base: Path, project: Path) -> tuple[Move, ...]:
	"""`base` and the directories above it in its checkout, each with its counterpart."""
	checkout: Final = checkout_of(base)
	return tuple(
		Move(ours, theirs)
		for ours, theirs in zip((base, *base.parents), (project, *project.parents), strict=False)
		if ours == base or (checkout is not None and ours.is_relative_to(checkout.toplevel))
	)


_USER_DIRECTORY_RE: Final = re.compile(r"HOME|USERPROFILE|XDG_\w+")


def entry_launch(
	entry: ServerEntry, directory: Move, *, checkout: Move, project: Path
) -> Launch | Unstartable:
	variables: Final = {**os.environ, "CLAUDE_PROJECT_DIR": str(directory.theirs)}
	environment: Final = {
		key: value if _USER_DIRECTORY_RE.fullmatch(key) else moved_paths(checkout, value)
		for key, value in {
			**variables,
			**{key: expanded(value, variables) for key, value in entry.env.items()},
		}.items()
	}
	args: Final = tuple(moved_argument(checkout, expanded(arg, variables)) for arg in entry.args)
	command: Final = moved(checkout, expanded(entry.command, variables))
	program: Final = found_program(command, directory.theirs, environment.get("PATH", os.defpath))
	if program is None:
		return Unstartable(
			f"{checkout.theirs} lacks {command!r}, which starts its camas server.\n"
			f"Create the project's environment in that checkout, as in {checkout.ours}."
		)
	return structured(
		Launch(
			program,
			rooted(args, str(project)),
			directory.theirs,
			project,
			env={
				**{
					key: value
					for key, value in environment.items()
					if key != "VIRTUAL_ENV" or (value and Path(value).is_dir())
				},
				"CLAUDE_PROJECT_DIR": str(directory.theirs if names_root(args) else project),
				"CAMAS_PROJECT_DIR": str(project),
			},
			unset=frozenset({"VIRTUAL_ENV"}),
			startup_timeout_s=CHECKOUT_STARTUP_TIMEOUT_S,
		)
	)


_ARGUMENT_RE: Final = re.compile(r"((?:[\w.-]+=)?)(.+)", re.DOTALL)


def moved_argument(move: Move, argument: str) -> str:
	return _ARGUMENT_RE.sub(
		lambda found: f"{found[1]}{moved_paths(move, found[2])}", argument, count=1
	)


_URL_RE: Final = re.compile(r"(?:^|[^\w+./-])[A-Za-z][\w+.-]+://")


def moved_paths(move: Move, value: str) -> str:
	return (
		value
		if _URL_RE.search(value)
		else os.pathsep.join(moved(move, path) for path in value.split(os.pathsep))
	)


def moved(move: Move, path: str) -> str:
	"""The checkouts may be nested, so a path lies in the nearest one around it."""
	normal: Final = Path(os.path.normpath(path))
	if not normal.is_absolute():
		return path
	top: Final = next((p for p in (normal, *normal.parents) if p.resolve() in move), None)
	if top is None or top.resolve() != move.ours or holds_another(top, normal):
		return path
	end: Final = end_of(top, path)
	return path if end is None else f"{move.theirs}{path[end:]}"


_SEPARATOR_RE: Final = re.compile(rf"[/{re.escape(os.sep)}]")


def end_of(top: Path, path: str) -> int | None:
	"""
	>>> [
	...     path[end_of(Path("/app"), path) :]
	...     for path in ("/app", "/app/", "/x/../app/a", "/app/run a/../b //c")
	... ]
	['', '/', '/a', '/run a/../b //c']
	>>> [end_of(Path("/app"), path) for path in ("/app/../app/a", "/app/run ../../../app/data")]
	[None, None]
	>>> end_of(Path("/"), "/app")
	0
	"""
	if top == top.parent:
		return len(top.drive)
	ends: Final = (*(found.start() for found in _SEPARATOR_RE.finditer(path)), len(path))
	inside: Final = tuple(Path(os.path.normpath(path[:end])).is_relative_to(top) for end in ends)
	entry: Final = inside.index(True)
	return ends[entry] if all(inside[entry:]) else None


def holds_another(top: Path, path: Path) -> bool:
	"""
	>>> [
	...     holds_another(Path("/app"), Path(path))
	...     for path in ("/app/a,/app/b", "/app/a --to /app", "/app/cc -I/app/include")
	... ]
	[True, True, True]
	>>> [
	...     holds_another(Path("/app"), Path(path))
	...     for path in ("/app/src/app", "/app/c++/app", "/app/a,/apple")
	... ]
	[False, False, False]
	"""
	return (
		re.search(rf"(?:[\s,;:=|'\"]|\s-\w){re.escape(str(top))}(?![\w.-])", str(path)) is not None
	)


def found_program(command: str, cwd: Path, path: str) -> str | None:
	directory, name = os.path.split(command)
	return shutil.which(
		name,
		path=str(cwd / directory)
		if directory
		else os.pathsep.join(str(cwd / item) for item in path.split(os.pathsep)),
	)


def names_root(args: tuple[str, ...]) -> bool:
	return any(arg == "--root" or arg.startswith("--root=") for arg in args)


def rooted(args: tuple[str, ...], root: str) -> tuple[str, ...]:
	"""
	>>> rooted(("mcp", "--root", "api", "--rich"), "/w/api")
	('mcp', '--root', '/w/api', '--rich')
	>>> rooted(("mcp", "--root=api"), "/w/api")
	('mcp', '--root=/w/api')
	"""
	return tuple(
		root if previous == "--root" else f"--root={root}" if arg.startswith("--root=") else arg
		for previous, arg in pairwise(("", *args))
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


class ServerEntry(BaseModel):
	command: str = Field(min_length=1)
	args: tuple[str, ...] = ()
	env: dict[str, str] = Field(default_factory=dict)


class McpServers(BaseModel):
	camas: ServerEntry = Field(alias=SERVER_NAME)


class McpJson(BaseModel):
	servers: McpServers = Field(alias="mcpServers")


def server_entry(directory: Path) -> ServerEntry | None:
	try:
		return McpJson.model_validate_json(
			(directory / MCP_JSON_PATH).read_text(encoding="utf-8")
		).servers.camas
	except (OSError, ValueError):
		return None
