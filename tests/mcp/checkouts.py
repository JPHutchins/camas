# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""One project in several git worktrees, and the server of its main checkout called the way Claude
Code calls it: each call announced by a ``PreToolUse`` hook naming the caller's directory."""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from itertools import count
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from mcp import types
from mcp.shared.memory import create_connected_server_and_client_session

from camas.mcp import serve
from camas.mcp.forward import own_launch

from ..repositories import git

if TYPE_CHECKING:
	from collections.abc import AsyncGenerator, Collection, Iterator
	from pathlib import Path

	from mcp.client.session import ClientSession


RICH: Final = serve.Compat()
TASKS: Final = (
	"from camas import Claude, Config, Task\n"
	"fix = Task(('python', 'fix.py', '{paths}'), paths='.', mutates=True)\n"
	"check = Task(('python', 'check.py', '{paths}'), paths='.')\n"
	"_ = Config(default_task=check, agent=Claude(fix=fix))\n"
)
TEXTS: Final = (
	"import pathlib, sys\n"
	"texts = [file for arg in sys.argv[1:] for file in "
	"([*pathlib.Path(arg).glob('*.txt')] if pathlib.Path(arg).is_dir() else [pathlib.Path(arg)])"
	" if file.exists()]\n"
)
FIX: Final = (
	f"{TEXTS}"
	"for file in texts:\n"
	"\tif 'ugly' in file.read_text(): file.write_text(file.read_text().replace('ugly', 'pretty'))\n"
)
CHECK: Final = (
	f"{TEXTS}"
	"bad = [f'{file.name}: {word}' for file in texts for word in file.read_text().split()"
	" if word in ('BAD', 'ugly')]\n"
	"sys.exit('\\n'.join(bad) or None)\n"
)


def create_project(directory: Path) -> Path:
	"""A committed project whose server Claude Code starts with this interpreter."""
	directory.mkdir()
	(directory / "tasks.py").write_text(TASKS)
	(directory / "fix.py").write_text(FIX)
	(directory / "check.py").write_text(CHECK)
	(directory / ".gitignore").write_text("__pycache__/\n.camas/\n.claude/\n")
	write_entry(directory, {"command": sys.executable, "args": ["-m", "camas", "mcp", "--plain"]})
	git(directory, "init", "-b", "main")
	git(directory, "add", ".")
	git(directory, "commit", "-m", "init")
	return directory.resolve()


def write_entry(directory: Path, entry: object) -> None:
	(directory / ".mcp.json").write_text(json.dumps({"mcpServers": {"camas": entry}}))


def write_program(directory: Path, name: str) -> Path:
	"""A file that a search of PATH takes for the program ``name``."""
	directory.mkdir(parents=True, exist_ok=True)
	program = directory / (f"{name}.exe" if sys.platform == "win32" else name)
	program.touch(mode=0o755)
	return program


class Agent(NamedTuple):
	"""The client of one server, making calls for agents in any directory."""

	client: ClientSession
	calls: Iterator[int]

	async def call(
		self, name: str, arguments: dict[str, Any], cwd: Path | None = None
	) -> types.CallToolResult:
		call = f"toolu_{next(self.calls)}"
		if cwd is not None:
			assert await self.hook(event="PreToolUse", cwd=str(cwd), call=call) == {}
		return await self.client.call_tool(name, arguments, meta={"claudecode/toolUseId": call})

	async def hook(self, **arguments: object) -> dict[str, str]:
		result = await self.client.call_tool("camas_hook", arguments)
		assert not result.isError
		(block,) = result.content
		assert isinstance(block, types.TextContent)
		output: dict[str, str] = json.loads(block.text)
		return output

	async def stop(
		self, cwd: Path, *, transcript: Path | None = None, **changed: str
	) -> dict[str, str]:
		"""The stop of subagent ``a1``, whose own worktree is named ``agent-a1``."""
		return await self.hook(
			**{
				"event": "SubagentStop",
				"cwd": str(cwd),
				"agent": "a1",
				"agent_type": "worker",
				"transcript": str(transcript or ""),
				"blocked": "false",
				"under": "60s",
				**changed,
			}
		)


@asynccontextmanager
async def serving(project: Path, *, compat: serve.Compat = RICH) -> AsyncGenerator[Agent]:
	session = serve.Session(serve.resolve_project(project), project, compat)
	async with create_connected_server_and_client_session(
		serve.build_server(session, own_launch(project))
	) as client:
		yield Agent(client, count())


def text(result: types.CallToolResult) -> str:
	return "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))


def write_transcript(path: Path, *edited: Path, refused: Collection[Path] = ()) -> Path:
	"""The transcript of a subagent that tried to write every ``edited`` file, the ``refused`` ones
	in vain."""

	def line(kind: str, *blocks: object) -> str:
		return json.dumps({"type": kind, "message": {"content": blocks}}) + "\n"

	def use(call: str, name: str, file: str) -> object:
		return {"type": "tool_use", "id": call, "name": name, "input": {"file_path": file}}

	def result(call: str, *, is_error: bool) -> object:
		return {"type": "tool_result", "tool_use_id": call, "is_error": is_error, "content": "x"}

	path.write_text(
		"".join(
			line(
				"assistant",
				{"type": "text", "text": "editing"},
				use(f"read-{number}", "Read", "/etc/hosts"),
				use(f"write-{number}", "Write", str(file)),
			)
			+ line(
				"user",
				result(f"read-{number}", is_error=False),
				result(f"write-{number}", is_error=file in refused),
			)
			for number, file in enumerate(edited)
		)
	)
	return path
