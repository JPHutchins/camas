# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""The live server contract of the camas MCP server, driven over real stdio: a package that changes
on disk (#412) and a cancelled call (#317)."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import select
import shutil
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import pytest
from mcp import types
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.shared.exceptions import McpError

from camas.mcp.run_dirs import RUN_LOG_KEEP
from camas.paths import camas_package_dir

from ..repositories import git
from .checkouts import write_transcript

if TYPE_CHECKING:
	from collections.abc import AsyncGenerator
	from typing import IO

	from ..children import LeafLine


@pytest.fixture
def installed(tmp_path: Path) -> Path:
	"""A copy of the camas package that a server runs from, so a test can change it on disk."""
	return Path(
		shutil.copytree(
			camas_package_dir(),
			tmp_path / "site" / "camas",
		)
	)


@pytest.fixture
def project(tmp_path: Path) -> Path:
	"""A project whose tasks.py records the process id of each process that evaluates it."""
	base = tmp_path / "project"
	(base / ".camas").mkdir(parents=True)
	(base / "tasks.py").write_text(
		"import os\n"
		"from pathlib import Path\n"
		"from camas import Task\n"
		"with (Path(__file__).parent / 'pids').open('a') as pids:\n"
		"\tpids.write(f'{os.getpid()}\\n')\n"
		"leaf = Task(('python', 'leaf.py'))\n"
	)
	return base


def _pids(project: Path) -> list[str]:
	return (project / "pids").read_text().split()


class _Server(NamedTuple):
	client: ClientSession
	messages: list[object]

	def list_changes(self) -> int:
		return sum(
			isinstance(message, types.ServerNotification)
			and isinstance(message.root, types.ToolListChangedNotification)
			for message in self.messages
		)

	async def docs(self) -> str:
		return _text(await self.client.call_tool("camas_docs", {}))


def _text(result: types.CallToolResult) -> str:
	return "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))


@asynccontextmanager
async def _serving(project: Path, site: Path, *args: str) -> AsyncGenerator[_Server]:
	messages: list[object] = []

	async def received(message: object) -> None:
		messages.append(message)

	with (project / "stderr.log").open("w") as errlog:
		async with (
			stdio_client(
				StdioServerParameters(
					command=sys.executable,
					args=list(args) if args else ["-m", "camas", "mcp"],
					cwd=project,
					env={
						**os.environ,
						"CLAUDE_PROJECT_DIR": str(project),
						"PYTHONPATH": os.pathsep.join(
							(str(site), *filter(None, (os.environ.get("PYTHONPATH"),)))
						),
					},
				),
				errlog=errlog,
			) as (read, write),
			ClientSession(read, write, message_handler=received) as client,
		):
			await client.initialize()
			yield _Server(client, messages)


def _append(source: Path, code: str) -> str:
	"""Add ``code`` to a module of the installed package, and return what it held before."""
	before = source.read_text(encoding="utf-8")
	source.write_text(f"{before}\n\n{code}\n", encoding="utf-8")
	return before


async def test_a_changed_package_answers_from_the_new_code_and_the_server_stays_up(
	installed: Path, project: Path
) -> None:
	async with _serving(project, installed.parent) as server:
		await server.client.list_tools()
		original = await server.docs()
		assert server.list_changes() == 0

		before = _append(
			installed / "mcp" / "serve.py",
			"def docs_text(resp): return 'answered by the new code'\n"
			"COMMAND_DESCRIPTION = 'listed by the new code'",
		)
		assert await server.docs() == "answered by the new code"
		assert server.list_changes() == 1
		listed = await server.client.list_tools()
		assert "listed by the new code" in [tool.description for tool in listed.tools]
		assert await server.docs() == "answered by the new code"

		(installed / "mcp" / "serve.py").write_text(before, encoding="utf-8")
		assert await server.docs() == original
		assert server.list_changes() == 2
		listed = await server.client.list_tools()
		assert "listed by the new code" not in [tool.description for tool in listed.tools]
	server_pid, *_, last_pid = _pids(project)
	assert last_pid == server_pid
	assert len(set(_pids(project))) == 4


async def test_the_hook_answers_after_the_package_is_gone(
	installed: Path, project: Path, tmp_path: Path
) -> None:
	"""With no package left to import from, only what the server loaded at startup can answer.
	Windows keeps the compiled modules that are loaded.
	"""
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	git(project, "init", "-b", "main")
	(project / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"check = Task(('python', '-c', 'raise SystemExit(\"RED\")'))\n"
		"_ = Config(default_task=check)\n"
	)
	async with _serving(project, installed.parent) as server:
		await server.client.list_tools()
		shutil.rmtree(installed, ignore_errors=True)
		assert not (installed / "__init__.py").exists()
		result = await server.client.call_tool(
			"camas_hook",
			{
				"event": "SubagentStop",
				"cwd": str(project),
				"agent": "a1",
				"agent_type": "worker",
				"transcript": str(write_transcript(tmp_path / "t.jsonl", project / "tasks.py")),
				"blocked": "false",
				"under": "60s",
			},
		)
	output = json.loads(_text(result))
	assert output["decision"] == "block"
	assert "RED" in output["reason"]


async def test_new_code_that_cannot_start_is_served_in_process_with_a_notice(
	installed: Path, project: Path
) -> None:
	async with _serving(project, installed.parent) as server:
		await server.client.list_tools()
		original = await server.docs()
		_append(installed / "mcp" / "serve.py", "def (")
		result = await server.client.call_tool("camas_docs", {})
		reply, notice = (c.text for c in result.content if isinstance(c, types.TextContent))
		assert not result.isError
		assert reply == original
		assert "did not start (SyntaxError: " in notice
		assert "Reconnect the MCP server" in notice
		assert result.structuredContent is not None
		assert result.structuredContent["warnings"] == [notice]
		assert len(notice.splitlines()) == 1
		assert {tool.name for tool in (await server.client.list_tools()).tools} >= {"camas_run"}
	assert "SyntaxError" in (project / "stderr.log").read_text()


async def test_a_process_that_dies_mid_call_is_an_error_and_the_call_is_not_repeated(
	installed: Path, project: Path
) -> None:
	async with _serving(project, installed.parent) as server:
		await server.client.list_tools()
		before = _append(
			installed / "mcp" / "serve.py",
			"def docs_text(resp):\n"
			"\twith open('effects', 'a') as effects:\n"
			"\t\teffects.write('once\\n')\n"
			"\tos._exit(3)",
		)
		result = await server.client.call_tool("camas_docs", {})
		assert result.isError
		assert "was not run again" in _text(result)
		assert (project / "effects").read_text() == "once\n"
		(installed / "mcp" / "serve.py").write_text(before, encoding="utf-8")
		assert not (await server.client.call_tool("camas_docs", {})).isError


async def test_cancelling_a_forwarded_run_stops_its_leaf(
	installed: Path, project: Path, leaf_line: LeafLine
) -> None:
	leaf_line.write_leaf(project)
	async with _serving(project, installed.parent) as server:
		_append(installed / "paths.py", "CHANGED = True")
		run = asyncio.create_task(server.client.call_tool("camas_run", {"task": "leaf"}))
		leaf = await leaf_line.started()
		await server.client.send_notification(
			types.ClientNotification(
				types.CancelledNotification(params=types.CancelledNotificationParams(requestId=1))
			)
		)
		with pytest.raises(McpError, match="cancelled"):
			await run
		await leaf.closed()
		assert not (await server.client.call_tool("camas_list", {})).isError


async def test_two_forwarded_runs_at_once_keep_their_own_logs(
	installed: Path, project: Path, leaf_line: LeafLine
) -> None:
	leaf_line.write_leaf(project)
	async with _serving(project, installed.parent) as server:
		_append(installed / "paths.py", "CHANGED = True")
		runs = asyncio.gather(
			*(server.client.call_tool("camas_run", {"task": "leaf"}) for _ in range(2))
		)
		leaves = [await leaf_line.started() for _ in range(2)]
		for leaf in leaves:
			leaf.release()
		assert [result.isError for result in await runs] == [False, False]
	assert sorted(d.name for d in (project / ".camas" / "runs" / "leaf").iterdir()) == ["1", "2"]


async def test_a_module_installed_after_startup_is_found_by_a_fresh_process(
	tmp_path: Path, installed: Path, project: Path
) -> None:
	"""Python reads ``.pth`` files only at startup (#384)."""
	late = tmp_path / "late"
	late.mkdir()
	(late / "late_package.py").write_text("COMMAND = 'echo late'\n")
	packages = tmp_path / "packages"
	packages.mkdir()
	(project / "tasks.py").write_text(
		"from camas import Task\nfrom late_package import COMMAND\nlate = Task(COMMAND)\n"
	)
	async with _serving(
		project,
		installed.parent,
		"-c",
		"import site, sys; site.addsitedir(sys.argv[1]); "
		"from camas.mcp.serve import serve_stdio; serve_stdio([])",
		str(packages),
	) as server:
		missing = await server.client.call_tool("camas_list", {})
		assert missing.isError
		assert "No module named 'late_package'" in _text(missing)
		(packages / "late.pth").write_text(f"{late}\n")
		found = await server.client.call_tool("camas_list", {})
		assert not found.isError
		assert "echo late" in _text(found)


def test_processes_allocating_run_logs_together_never_share_a_directory(tmp_path: Path) -> None:
	"""As many runs as are kept, because a number is free again once its run is pruned."""
	camas_dir = tmp_path / ".camas"
	runs_each = RUN_LOG_KEEP // 2
	allocate = (
		"import sys; from pathlib import Path; from camas.mcp.run_dirs import create_run_log_dir\n"
		"print('ready', flush=True); sys.stdin.readline()\n"
		f"for _ in range({runs_each}): print(create_run_log_dir(Path(sys.argv[1]), 'ci').name)"
	)
	processes = [
		subprocess.Popen(
			[sys.executable, "-c", allocate, str(camas_dir)],
			stdin=subprocess.PIPE,
			stdout=subprocess.PIPE,
			text=True,
		)
		for _ in range(2)
	]
	for process in processes:
		assert cast("IO[str]", process.stdout).readline() == "ready\n"
	for process in processes:
		cast("IO[str]", process.stdin).write("\n")
		cast("IO[str]", process.stdin).flush()
	numbers = [n for process in processes for n in process.communicate(timeout=30)[0].split()]
	assert [process.returncode for process in processes] == [0, 0]
	assert sorted(map(int, numbers)) == list(range(1, 2 * runs_each + 1))


@pytest.mark.skipif(sys.platform == "win32", reason="select on pipes is POSIX-only")
def test_stderr_prefers_the_drain_buffer() -> None:
	"""With a drain thread present, the failure report reads its buffer — not the pipe, which
	the drain may already have consumed."""
	assert _stderr(None, [b"oops\n"]) == "oops\n"


@pytest.mark.skipif(sys.platform == "win32", reason="select on pipes is POSIX-only")
def test_readline_raises_on_early_eof() -> None:
	"""A server that dies before writing fails with the EOF report, not a hang."""
	server = subprocess.Popen(
		[sys.executable, "-c", "pass"],
		stdin=subprocess.PIPE,
		stdout=subprocess.PIPE,
		stderr=subprocess.PIPE,
		text=True,
		bufsize=1,
	)
	try:
		with pytest.raises(_ServerEofError, match="server closed stdout"):
			_readline(server)
	finally:
		server.wait()
		cast("IO[str]", server.stdin).close()
		cast("IO[str]", server.stdout).close()
		cast("IO[str]", server.stderr).close()


@pytest.mark.skipif(sys.platform == "win32", reason="select on pipes is POSIX-only")
def test_readline_times_out_with_stderr() -> None:
	"""A server that never writes fails at the deadline with its stderr, not a hang."""
	server = subprocess.Popen(
		[
			sys.executable,
			"-c",
			"import sys, time; print('oops', file=sys.stderr); sys.stderr.flush(); time.sleep(5)",
		],
		stdin=subprocess.PIPE,
		stdout=subprocess.PIPE,
		stderr=subprocess.PIPE,
		text=True,
		bufsize=1,
	)
	try:
		with pytest.raises(_ServerEofError, match="timed out waiting for the server"):
			_readline(server, timeout=0.5)
	finally:
		server.kill()
		server.wait()
		cast("IO[str]", server.stdin).close()
		cast("IO[str]", server.stdout).close()
		cast("IO[str]", server.stderr).close()


class _ServerEofError(AssertionError):
	"""The live server died or stalled — distinguishable from a bad answer by the e2e guard."""


def _readline(
	server: subprocess.Popen[str],
	timeout: float = 15.0,
	stderr_chunks: list[bytes] | None = None,
) -> str:
	"""One full JSON-RPC line from the live server, bounded: a reader thread feeds a queue so a
	server wedged mid-line fails at the deadline instead of hanging the suite. ``stderr_chunks``
	is the drain thread's buffer when one exists — the failure report reads it instead of the
	pipe, so the two readers never race.

	Raises:
		_ServerEofError: on the deadline or an early EOF, with the server's stderr when it has
			written any.
	"""
	assert server.stdout is not None
	stdout: IO[str] = server.stdout
	lines: queue.Queue[str] = queue.Queue()

	def reader() -> None:
		lines.put(stdout.readline())

	threading.Thread(target=reader, daemon=True).start()
	try:
		line = lines.get(timeout=timeout)
	except queue.Empty:
		raise _ServerEofError(
			f"timed out waiting for the server; stderr: {_stderr(server, stderr_chunks)!r}"
		) from None
	if not line:
		raise _ServerEofError(
			f"server closed stdout before responding; stderr: {_stderr(server, stderr_chunks)!r}"
		)
	return line


_MAX_DIAGNOSTIC_BYTES = 65536


def _stderr(  # pragma: no cover  # behavior pinned by tests; coverage misreports the dispatch arc
	server: subprocess.Popen[str] | None, chunks: list[bytes] | None = None
) -> str:
	"""The server's stderr for a failure report: the drain thread's buffer when one exists (so
	the two readers never race), else a bounded direct read — capped, because a server flooding
	stderr must not make the diagnostic grow or block without end."""
	if chunks is not None:
		return b"".join(chunks)[:_MAX_DIAGNOSTIC_BYTES].decode(errors="replace")
	if (
		server is None or server.stderr is None
	):  # pragma: no cover  # only the unit test passes None
		return ""
	fd = server.stderr.fileno()
	data = b""
	while (
		len(data) < _MAX_DIAGNOSTIC_BYTES
	):  # pragma: no cover  # only a flooding server exits by the cap
		ready, _, _ = select.select([fd], [], [], 0.05)
		if not ready:
			break
		chunk = os.read(fd, 4096)
		if not chunk:  # pragma: no cover  # EOF on a dead server's pipe
			break
		data += chunk
	return data.decode(errors="replace")


def _write(server: subprocess.Popen[str], message: dict[str, Any]) -> None:
	assert server.stdin is not None
	server.stdin.write(json.dumps(message) + "\n")
	server.stdin.flush()


@pytest.mark.skipif(sys.platform == "win32", reason="select on pipes is POSIX-only")
def test_live_server_survives_a_cancelled_call_and_answers_the_next(tmp_path: Path) -> None:
	"""#317: cancelling an in-flight ``camas_run`` kills its leaf and leaves the server serving the
	next request. The cancelled id never gets a result — mcp 1.x still answers it with a
	``Request cancelled`` error (python-sdk#2480, fixed in mcp 2), which this tolerates."""
	pid_file = tmp_path / "leaf.pid"
	pid_file.touch()
	(tmp_path / "leaf.py").write_text(
		"import os, pathlib, time\n"
		"pathlib.Path('leaf.pid').write_text(str(os.getpid()))\n"
		"time.sleep(60)\n"
	)
	(tmp_path / "tasks.py").write_text(
		"from camas import Task\nslow = Task(('python', 'leaf.py'))\n"
	)
	server = subprocess.Popen(
		[
			sys.executable,
			"-c",
			"import sys; from camas.mcp.serve import serve_stdio; serve_stdio(sys.argv[1:])",
			"--plain",
		],
		cwd=tmp_path,
		stdin=subprocess.PIPE,
		stdout=subprocess.PIPE,
		stderr=subprocess.PIPE,
		text=True,
		bufsize=1,
	)
	assert server.stdin is not None
	assert server.stdout is not None
	assert server.stderr is not None
	stderr_chunks: list[bytes] = []
	stderr_fd = server.stderr.fileno()

	def drain() -> None:
		for chunk in iter(lambda: os.read(stderr_fd, 4096), b""):
			stderr_chunks.append(chunk)  # pragma: no cover  # noqa: PERF402

	threading.Thread(target=drain, daemon=True).start()
	try:
		_write(
			server,
			{
				"jsonrpc": "2.0",
				"id": 0,
				"method": "initialize",
				"params": {
					"protocolVersion": "2025-06-18",
					"capabilities": {},
					"clientInfo": {"name": "t", "version": "1"},
				},
			},
		)
		assert '"id":0' in _readline(server, stderr_chunks=stderr_chunks)
		_write(server, {"jsonrpc": "2.0", "method": "notifications/initialized"})
		_write(
			server,
			{
				"jsonrpc": "2.0",
				"id": 1,
				"method": "tools/call",
				"params": {"name": "camas_run", "arguments": {"task": "slow"}},
			},
		)
		deadline = time.monotonic() + 15
		while not pid_file.read_text() and time.monotonic() < deadline:
			time.sleep(0.05)
		assert pid_file.read_text(), "the leaf wrote no process id within 15 s"
		leaf = int(pid_file.read_text())
		_write(
			server,
			{"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}},
		)
		_write(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
		answers: dict[int, dict[str, Any]] = {}
		while 2 not in answers:
			message = json.loads(_readline(server, stderr_chunks=stderr_chunks))
			answers[message["id"]] = message
		assert "result" not in answers.get(1, {})
		assert any(tool["name"] == "camas_run" for tool in answers[2]["result"]["tools"])
		assert server.poll() is None
		deadline = time.monotonic() + 15
		while time.monotonic() < deadline:  # pragma: no branch  # a surviving leaf fails below
			try:
				os.kill(leaf, 0)
			except ProcessLookupError:
				break
			time.sleep(0.05)  # pragma: no cover  # only a leaf still being reaped takes this
		with pytest.raises(ProcessLookupError):
			os.kill(leaf, 0)
	finally:
		server.stdin.close()
		try:
			server.wait(timeout=15)
		except subprocess.TimeoutExpired:  # pragma: no cover  # only a wedged server takes this
			server.kill()
			server.wait()
		server.stdout.close()
		server.stderr.close()
	assert server.returncode == 0
