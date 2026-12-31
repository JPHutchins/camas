# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""One call answered by a fresh server process, against real processes."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, TextIO

import pytest
from mcp import types
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.memory import create_connected_server_and_client_session

import camas
from camas.mcp import forward, serve
from camas.mcp.forward import Broke, Launch, NeverStarted, Replied

if TYPE_CHECKING:
	from collections.abc import AsyncGenerator, Awaitable, Callable

	from mcp.client.session import ClientSession

	from ..children import LeafLine

ANSWERS_INITIALIZE = (
	"import json, os, sys, time\n"
	"request = json.loads(sys.stdin.readline())\n"
	"result = {'protocolVersion': '2025-06-18', 'capabilities': {},"
	" 'serverInfo': {'name': 'fake', 'version': '0'}}\n"
	"def answer(): print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}),"
	" flush=True)\n"
)


@pytest.fixture
def package(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	"""Point ``camas.__file__`` at a scratch package so snapshot tests don't touch the real one."""
	pkg = tmp_path / "pkg"
	pkg.mkdir()
	(pkg / "__init__.py").write_text("")
	(pkg / "a.py").write_text("x = 1\n")
	(pkg / "py.typed").write_text("")
	monkeypatch.setattr(camas, "__file__", str(pkg / "__init__.py"))
	return pkg


def _real(project: Path) -> Launch:
	return Launch(sys.executable, ("-m", "camas", "mcp"), project, project)


def _script(project: Path, code: str) -> Launch:
	return Launch(sys.executable, ("-c", code), project, project)


def _text(result: types.CallToolResult) -> str:
	return "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))


def _tasks(project: Path, source: str = "lint = Task('echo hi')") -> None:
	(project / "tasks.py").write_text(f"from camas import Task\n{source}\n")


@asynccontextmanager
async def _connected(project: Path, launch: Launch) -> AsyncGenerator[ClientSession]:
	session = serve.Session(serve.resolve_project(project), project, serve.Compat())
	async with create_connected_server_and_client_session(
		serve.build_server(session, launch)
	) as client:
		yield client


async def test_a_reply_arrives_with_its_structured_content(tmp_path: Path) -> None:
	_tasks(tmp_path)
	reply = await forward.forward(_real(tmp_path), "camas_list", {})
	assert isinstance(reply, Replied)
	assert not reply.result.isError
	assert reply.result.structuredContent is not None
	assert [task["name"] for task in reply.result.structuredContent["tasks"]] == ["lint"]


async def test_a_tool_error_is_a_reply(tmp_path: Path) -> None:
	_tasks(tmp_path)
	reply = await forward.forward(_real(tmp_path), "camas_run", {"task": "nope"})
	assert isinstance(reply, Replied)
	assert reply.result.isError
	assert "nope" in _text(reply.result)


async def test_the_process_serves_the_project_it_was_given_with_this_environment(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("CAMAS_TEST_INHERITED", "inherited")
	monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "elsewhere"))
	project = tmp_path / "project"
	project.mkdir()
	(project / "leaf.py").write_text(
		"import json, os, pathlib\npathlib.Path('env.json').write_text(json.dumps(dict(os.environ)))\n"
	)
	_tasks(project, "env = Task(('python', 'leaf.py'))")
	launch = _real(project)._replace(cwd=tmp_path, env={"CAMAS_TEST_OWN": "own"})
	reply = await forward.forward(launch, "camas_run", {"task": "env"})
	assert isinstance(reply, Replied)
	env = (project / "env.json").read_text()
	assert '"CAMAS_TEST_INHERITED": "inherited"' in env
	assert '"CAMAS_TEST_OWN": "own"' in env
	assert forward.CHILD_ROOT_ENV not in env


async def test_a_command_that_does_not_exist_never_started(tmp_path: Path) -> None:
	launch = _real(tmp_path)._replace(command=str(tmp_path / "missing"))
	assert isinstance(await forward.forward(launch, "camas_list", {}), NeverStarted)


async def test_a_process_that_exits_at_startup_reports_its_last_words(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	launch = _script(tmp_path, "import sys; sys.stdin.readline(); sys.exit('half\\ninstalled')")
	assert await forward.forward(launch, "camas_list", {}) == NeverStarted("installed")
	assert "half\ninstalled" in capsys.readouterr().err


async def test_a_process_gone_before_the_first_message_reports_its_last_words(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	wait_until: Callable[[Callable[[], bool], float], Awaitable[None]],
) -> None:
	@asynccontextmanager
	async def connected_late(
		server: StdioServerParameters, errlog: TextIO
	) -> AsyncGenerator[object]:
		async with stdio_client(server, errlog=errlog) as streams:
			await wait_until((tmp_path / "deaf").exists, 30.0)
			yield streams

	monkeypatch.setattr(forward, "stdio_client", connected_late)
	launch = _script(
		tmp_path,
		"import os, sys, time\n"
		"print('no module', file=sys.stderr, flush=True)\n"
		"os.close(0); open('deaf', 'w').close(); time.sleep(5)",
	)
	assert await forward.forward(launch, "camas_list", {}) == NeverStarted("no module")


async def test_a_process_that_speaks_another_protocol_never_started(tmp_path: Path) -> None:
	other = ANSWERS_INITIALIZE.replace("2025-06-18", "1999-01-01")
	launch = _script(tmp_path, f"{other}print('hello', file=sys.stderr); answer()")
	reply = await forward.forward(launch, "camas_list", {})
	assert isinstance(reply, NeverStarted)
	assert "1999-01-01" in reply.reason


async def test_a_process_that_never_answers_is_given_up_on(tmp_path: Path) -> None:
	launch = _script(tmp_path, "import sys; sys.stdin.read()")._replace(startup_timeout_s=0.2)
	reply = await forward.forward(launch, "camas_list", {})
	assert reply == NeverStarted("it did not answer within 0.2 s")


async def test_a_process_that_exits_after_the_request_broke(tmp_path: Path) -> None:
	launch = _script(
		tmp_path, f"{ANSWERS_INITIALIZE}answer(); sys.stdin.readline(); sys.stdin.readline()"
	)
	assert await forward.forward(launch, "camas_list", {}) == Broke("Connection closed")


async def test_a_process_that_stops_reading_is_not_an_exception(tmp_path: Path) -> None:
	launch = _script(tmp_path, f"{ANSWERS_INITIALIZE}os.close(0); answer(); time.sleep(1)")
	assert not isinstance(await forward.forward(launch, "camas_list", {}), Replied)


@pytest.mark.parametrize("error", [OSError("teardown"), RuntimeError("teardown")])
async def test_an_error_while_stopping_the_process_keeps_the_reply(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
	@asynccontextmanager
	async def failing_to_stop(
		server: StdioServerParameters, errlog: TextIO
	) -> AsyncGenerator[object]:
		async with stdio_client(server, errlog=errlog) as streams:
			yield streams
		raise error

	_tasks(tmp_path)
	monkeypatch.setattr(forward, "stdio_client", failing_to_stop)
	assert isinstance(await forward.forward(_real(tmp_path), "camas_list", {}), Replied)


async def test_a_cancelled_call_stops_the_process_and_its_leaf(
	tmp_path: Path, leaf_line: LeafLine
) -> None:
	leaf_line.write_leaf(tmp_path)
	_tasks(tmp_path, "leaf = Task(('python', 'leaf.py'))")
	call = asyncio.create_task(forward.forward(_real(tmp_path), "camas_run", {"task": "leaf"}))
	leaf = await leaf_line.started()
	call.cancel()
	with pytest.raises(asyncio.CancelledError):
		await call
	await leaf.closed()


def test_own_launch_repeats_this_process(tmp_path: Path) -> None:
	assert forward.own_launch(tmp_path) == Launch(
		sys.executable, tuple(sys.orig_argv[1:]), Path.cwd(), tmp_path
	)


@pytest.mark.parametrize(
	"program", ["/env/bin/camas", "bin/camas", "bin/camas.exe", "bin/camas.EXE"]
)
def test_own_command_names_the_program(monkeypatch: pytest.MonkeyPatch, program: str) -> None:
	monkeypatch.setattr(sys, "argv", [str(Path(program)), "mcp"])
	assert forward.own_command() == ((Path.cwd() / program).as_posix(),)


@pytest.mark.parametrize("script", ["/site/camas/__main__.py", "tasks.py", "camas.py", "-c"])
def test_own_command_starts_the_package(monkeypatch: pytest.MonkeyPatch, script: str) -> None:
	monkeypatch.setattr(sys, "argv", [str(Path(script)), "mcp"])
	monkeypatch.setattr(sys, "executable", str(Path("env/bin/python")))
	assert forward.own_command() == (
		(Path.cwd() / "env/bin/python").as_posix(),
		"-m",
		"camas",
	)


def test_package_snapshot_tracks_content_not_metadata(package: Path) -> None:
	"""Content identity: a same-size edit whose mtime is restored still changes the snapshot,
	so a metadata-only comparison cannot mask it."""
	edited = package / "a.py"
	mtime_ns = edited.stat().st_mtime_ns
	size = edited.stat().st_size
	before = forward.package_snapshot()
	edited.write_text("y = 2\n")
	os.utime(edited, ns=(mtime_ns, mtime_ns))
	assert edited.stat().st_size == size
	assert before != forward.package_snapshot()


async def test_an_unreadable_package_counts_as_unchanged(
	package: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	installed = forward.Package(forward.package_snapshot())
	notified: list[str] = []

	async def notify() -> None:
		notified.append("changed")

	(package / "a.py").write_text("y = 2\n")
	with monkeypatch.context() as unreadable:

		def locked(_: Path) -> bytes:
			raise PermissionError("locked")

		unreadable.setattr(Path, "read_bytes", locked)
		assert not await installed.changed(notify)
	assert notified == []
	assert await installed.changed(notify)
	assert await installed.changed(notify)
	assert notified == ["changed"]


async def test_a_changed_package_is_served_by_a_fresh_process(
	tmp_path: Path, package: Path
) -> None:
	_tasks(tmp_path)
	async with _connected(tmp_path, _real(tmp_path)) as client:
		(package / "a.py").write_text("y = 2\n")
		assert "camas_run" in [tool.name for tool in (await client.list_tools()).tools]
		result = await client.call_tool("camas_list", {})
		assert "lint" in _text(result)
		assert "Reconnect" not in _text(result)


async def test_a_changed_package_that_cannot_start_is_served_here_with_a_notice(
	tmp_path: Path, package: Path
) -> None:
	_tasks(tmp_path)
	async with _connected(tmp_path, _script(tmp_path, "raise SystemExit('broken')")) as client:
		(package / "a.py").write_text("y = 2\n")
		assert "camas_run" in [tool.name for tool in (await client.list_tools()).tools]
		result = await client.call_tool("camas_list", {})
		assert not result.isError
		assert "lint" in _text(result)
		assert "Reconnect the MCP server" in _text(result)


async def test_a_fresh_process_that_breaks_is_a_tool_error(tmp_path: Path, package: Path) -> None:
	_tasks(tmp_path)
	launch = _script(
		tmp_path, f"{ANSWERS_INITIALIZE}answer(); sys.stdin.readline(); sys.stdin.readline()"
	)
	async with _connected(tmp_path, launch) as client:
		(package / "a.py").write_text("y = 2\n")
		result = await client.call_tool("camas_list", {})
		assert result.isError
		assert "camas_list failed in the fresh camas process" in _text(result)


async def test_a_module_missing_here_and_a_process_that_cannot_start_report_the_module(
	tmp_path: Path,
) -> None:
	_tasks(tmp_path, "import module_nobody_installed")
	async with _connected(tmp_path, _script(tmp_path, "raise SystemExit('broken')")) as client:
		result = await client.call_tool("camas_list", {})
		assert result.isError
		assert "module_nobody_installed" in _text(result)
		assert "Reconnect" not in _text(result)
