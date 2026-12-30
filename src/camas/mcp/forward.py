# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, Generic, NamedTuple, TextIO, TypeAlias, TypeVar

import anyio
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import McpError
from pydantic import BaseModel

from camas.paths import camas_package_dir

from ..core.render import strip_ansi
from ..main.state import LoadErr, LoadOk

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Awaitable, Callable, Generator, Mapping

	from ..main.state import TasksState

CHILD_ROOT_ENV: Final = "CAMAS_MCP_CHILD_ROOT"
STARTUP_TIMEOUT_S: Final = 30.0
EXITED: Final = "it exited before answering"

ReplyT = TypeVar("ReplyT", bound=BaseModel)


class Launch(NamedTuple):
	command: str
	args: tuple[str, ...]
	cwd: Path
	project: Path
	env: Mapping[str, str] = MappingProxyType({})
	unset: frozenset[str] = frozenset()
	startup_timeout_s: float = STARTUP_TIMEOUT_S


@dataclass(frozen=True, slots=True)
class Replied(Generic[ReplyT]):
	result: ReplyT


class NeverStarted(NamedTuple):
	"""The request was not sent."""

	reason: str


class Broke(NamedTuple):
	"""The request was sent and may have taken effect."""

	reason: str


Forwarded: TypeAlias = Replied[ReplyT] | NeverStarted | Broke


class PackageFile(NamedTuple):
	path: str
	digest: str


@dataclass(slots=True)
class Package:
	installed: frozenset[PackageFile]
	seen: frozenset[PackageFile] = field(init=False)

	def __post_init__(self) -> None:
		self.seen = self.installed

	async def changed(self, on_new_content: Callable[[], Awaitable[None]]) -> bool:
		try:
			now = await asyncio.to_thread(package_snapshot)
		except OSError:
			return False
		if now != self.seen:
			self.seen = now
			await on_new_content()
		return now != self.installed


async def answer_fresh(
	launch: Launch,
	name: str,
	arguments: dict[str, Any],
	in_process: Callable[[], Awaitable[types.CallToolResult]],
	*,
	changed: bool,
) -> types.CallToolResult:
	reply: Final = await forward(launch, name, arguments)
	match reply:
		case Replied(result=result):
			return result
		case Broke(reason=reason):
			return tool_error(broke_message(name, reason))
		case NeverStarted(reason=reason):
			served: Final = await in_process()
			return with_notice(served, stale_notice(reason)) if changed else served
		case _:
			assert_never(reply)


async def fresh_tools(launch: Launch) -> list[types.Tool] | None:
	reply: Final = await exchange(
		launch, types.ClientRequest(types.ListToolsRequest()), types.ListToolsResult
	)
	match reply:
		case Replied(result=result):
			return result.tools
		case NeverStarted() | Broke():
			return None
		case _:
			assert_never(reply)


async def forward(
	launch: Launch, name: str, arguments: dict[str, Any]
) -> Forwarded[types.CallToolResult]:
	return await exchange(
		launch,
		types.ClientRequest(
			types.CallToolRequest(
				params=types.CallToolRequestParams(name=name, arguments=arguments)
			)
		),
		types.CallToolResult,
	)


async def exchange(
	launch: Launch, request: types.ClientRequest, result_type: type[ReplyT]
) -> Forwarded[ReplyT]:
	"""The conversation is a task of its own because a cancelled anyio scope refuses every later await
	inside it, which would kill the process without letting it stop its leaves.

	Raises:
		CancelledError: once the process has stopped, when the caller is cancelled.
	"""
	conversation: Final = asyncio.create_task(converse(launch, request, result_type))
	try:
		return await asyncio.shield(conversation)
	except asyncio.CancelledError:
		conversation.cancel()
		with anyio.CancelScope(shield=True):
			await asyncio.wait({conversation})
		raise


async def converse(
	launch: Launch, request: types.ClientRequest, result_type: type[ReplyT]
) -> Forwarded[ReplyT]:
	with temporary_text() as stderr:
		try:
			reply: Final = await reply_over_stdio(launch, stderr, request, result_type)
		finally:
			print(read_all(stderr), end="", file=sys.stderr)
		return with_last_words(reply, read_all(stderr))


async def reply_over_stdio(
	launch: Launch, stderr: TextIO, request: types.ClientRequest, result_type: type[ReplyT]
) -> Forwarded[ReplyT]:
	sending: Final = asyncio.Event()
	replied: Final[asyncio.Future[Forwarded[ReplyT]]] = asyncio.get_running_loop().create_future()

	async def talk(session: ClientSession) -> None:
		unstarted: Final = await start(session, launch.startup_timeout_s)
		if unstarted is not None:
			replied.set_result(unstarted)
			return
		sending.set()
		replied.set_result(await ask(session, request, result_type))

	failure: Final = await connection_failure(launch, stderr, talk)
	if failure is not None:
		print(f"camas mcp: the connection to a fresh server broke: {failure!r}", file=sys.stderr)
	if replied.done():
		return replied.result()
	return (
		Broke(EXITED)
		if sending.is_set()
		else NeverStarted(str(failure) if isinstance(failure, OSError) else EXITED)
	)


async def connection_failure(
	launch: Launch, stderr: TextIO, talk: Callable[[ClientSession], Awaitable[None]]
) -> Exception | None:
	try:
		async with (
			stdio_client(server_parameters(launch), errlog=stderr) as (read, write),
			ClientSession(read, write) as session,
		):
			await talk(session)
	except Exception as e:
		return e
	return None


def with_last_words(reply: Forwarded[ReplyT], output: str) -> Forwarded[ReplyT]:
	r"""
	>>> with_last_words(NeverStarted(EXITED), "Traceback:\nImportError: no module")
	NeverStarted(reason='ImportError: no module')
	>>> with_last_words(NeverStarted(EXITED), "")
	NeverStarted(reason='it exited before answering')
	>>> with_last_words(NeverStarted("it did not answer within 30 s"), "Downloading")
	NeverStarted(reason='it did not answer within 30 s')
	>>> with_last_words(Broke(EXITED), "KeyError: 'x'")
	Broke(reason='it exited before answering')
	"""
	match reply:
		case NeverStarted(reason=reason):
			return NeverStarted(last_line(output) or EXITED) if reason == EXITED else reply
		case Replied() | Broke():
			return reply
		case _:
			assert_never(reply)


@contextmanager
def temporary_text() -> Generator[TextIO]:
	"""`tempfile.TemporaryFile` is no `TextIO` on Windows."""
	with (
		tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory,
		Path(directory, "text").open("w+", encoding="utf-8", errors="replace") as file,
	):
		yield file


async def start(session: ClientSession, timeout_s: float) -> NeverStarted | None:
	try:
		with anyio.fail_after(timeout_s):
			await session.initialize()
	except TimeoutError:
		return NeverStarted(f"it did not answer within {timeout_s:g} s")
	except Exception as e:
		return NeverStarted(EXITED if is_connection_closed(e) else str(e))
	return None


def is_connection_closed(e: Exception) -> bool:
	return isinstance(e, McpError) and e.error.code == types.CONNECTION_CLOSED


async def ask(
	session: ClientSession, request: types.ClientRequest, result_type: type[ReplyT]
) -> Replied[ReplyT] | Broke:
	"""Sends the request itself: `ClientSession.call_tool` also lists the tools, and raises on a
	result their schema rejects.
	"""
	try:
		return Replied(await session.send_request(request, result_type))
	except Exception as e:
		return Broke(str(e))


def server_parameters(launch: Launch) -> StdioServerParameters:
	return StdioServerParameters(
		command=launch.command,
		args=list(launch.args),
		cwd=launch.cwd,
		env={
			**{key: value for key, value in os.environ.items() if key not in launch.unset},
			"CLAUDE_PROJECT_DIR": str(launch.project),
			**launch.env,
			CHILD_ROOT_ENV: str(launch.project),
		},
	)


def own_launch(project: Path) -> Launch:
	return Launch(sys.executable, tuple(sys.orig_argv[1:]), Path.cwd(), project)


def own_command() -> tuple[str, ...]:
	program: Final = Path(sys.argv[0])
	if program.name.lower().removesuffix(".exe") == "camas":
		return (program.absolute().as_posix(),)
	return (Path(sys.executable).absolute().as_posix(), "-m", "camas")


def take_child_root() -> Path | None:
	"""
	>>> os.environ[CHILD_ROOT_ENV] = os.environ["CAMAS_PROJECT_DIR"] = str(Path.cwd())
	>>> take_child_root() == Path.cwd().resolve(), "CAMAS_PROJECT_DIR" in os.environ
	(True, False)
	>>> take_child_root() is None
	True
	"""
	root: Final = os.environ.pop(CHILD_ROOT_ENV, None)
	if not root:
		return None
	os.environ.pop("CAMAS_PROJECT_DIR", None)
	return Path(root).resolve()


def read_all(file: TextIO) -> str:
	file.seek(0)
	return file.read()


def last_line(text: str) -> str:
	r"""
	>>> last_line("Traceback:\n  File ...\nSyntaxError: invalid syntax\n\n")
	'SyntaxError: invalid syntax'
	>>> last_line("")
	''
	"""
	return next(
		(line.strip() for line in reversed(strip_ansi(text).splitlines()) if line.strip()), ""
	)


def with_notice(result: types.CallToolResult, notice: str) -> types.CallToolResult:
	"""An error has no structured part, and a camas of another version may have no `warnings`."""
	answer: Final = result.structuredContent
	return result.model_copy(
		update={
			"content": [*result.content, types.TextContent(type="text", text=notice)],
			"structuredContent": None
			if answer is None
			else {**answer, "warnings": [*answer.get("warnings", ()), notice]},
		}
	)


def stale_notice(reason: str) -> str:
	return (
		"camas changed on disk since this server started, but the new version "
		f"did not start ({reason}), so the old one answered. "
		"Reconnect the MCP server to load the new version."
	)


def broke_message(name: str, reason: str) -> str:
	"""
	>>> broke_message("camas_run", "Connection closed").splitlines()[0]
	'camas_run failed in the fresh camas process that was running it: Connection closed.'
	"""
	return (
		f"{name} failed in the fresh camas process that was running it: {reason}.\n"
		"It may have taken effect, and was not run again."
	)


def tool_error(text: str) -> types.CallToolResult:
	return types.CallToolResult(content=[types.TextContent(type="text", text=text)], isError=True)


def missing_module(project: TasksState) -> bool:
	"""A module installed through a new `.pth` file is importable only in a process started since.

	>>> missing_module(LoadErr(Path("tasks.py"), ModuleNotFoundError("No module named 'late'")))
	True
	>>> missing_module(LoadErr(Path("tasks.py"), ImportError("cannot import name 'x'")))
	False
	"""
	match project:
		case LoadErr(exception=exception):
			return isinstance(exception, ModuleNotFoundError)
		case LoadOk():
			return False
		case _:
			assert_never(project)


def package_snapshot() -> frozenset[PackageFile]:
	root: Final = camas_package_dir()
	return frozenset(
		file
		for directory, _, names in os.walk(root)
		for name in names
		if name.endswith((".py", ".so", ".pyd"))
		and (file := package_file(root, Path(directory, name))) is not None
	)


def package_file(root: Path, path: Path) -> PackageFile | None:
	"""
	>>> package_file(Path("/"), Path("/deleted_since_it_was_listed.py")) is None
	True
	"""
	try:
		return PackageFile(
			path.relative_to(root).as_posix(), hashlib.sha256(path.read_bytes()).hexdigest()
		)
	except FileNotFoundError:
		return None
