# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A signal ends a run without a terminal, and nothing it started stays."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

from camas import Pipe, Task
from camas.core import stop as stop_module
from camas.core.execution import run
from camas.core.hook_event import settled_marker
from camas.core.stop import StoppedBy, dying_of_signals, stoppable

from ..children import NoticesTheCompletionOfTheFirstLeaf

if TYPE_CHECKING:
	from collections.abc import Awaitable, Callable, Generator
	from pathlib import Path

	from ..children import LeafLine

if sys.platform != "win32":  # pragma: no branch
	STOPS = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT, signal.SIGQUIT)

	class DiedError(BaseException):
		pass

	@pytest.fixture(autouse=True)
	def no_signal_is_ignored() -> Generator[None]:
		"""`nohup`, or a script's background job, has tests inherit some that are."""
		inherited = {signum: signal.getsignal(signum) for signum in STOPS}
		for signum in STOPS:
			signal.signal(signum, signal.default_int_handler)
		try:
			yield
		finally:
			for signum, handler in inherited.items():
				signal.signal(signum, handler)

	@pytest.fixture
	def died_of(monkeypatch: pytest.MonkeyPatch) -> Generator[list[int]]:
		"""Stands in for the process's death, and takes the deadline of a stop back."""
		signums: list[int] = []

		def die(signum: int) -> NoReturn:
			signums.append(signum)
			raise DiedError

		monkeypatch.setattr(stop_module, "die_of", die)
		try:
			yield signums
		finally:
			signal.setitimer(signal.ITIMER_REAL, 0)
			signal.signal(signal.SIGALRM, signal.SIG_DFL)

	async def test_the_first_signal_cancels_the_work_and_later_ones_leave_its_cleanup_alone(
		died_of: list[int],
	) -> None:
		steps: list[str] = []

		async def work() -> None:
			try:
				signal.raise_signal(signal.SIGINT)
				await asyncio.Event().wait()
			finally:
				signal.raise_signal(signal.SIGTERM)
				await asyncio.sleep(0)
				steps.append(f"cleaned up, died of {died_of}")

		with pytest.raises(DiedError):
			await stoppable(work())
		assert steps == ["cleaned up, died of []"]
		assert died_of == [signal.SIGINT]

	async def test_a_signal_that_lands_as_the_work_ends_still_counts(died_of: list[int]) -> None:
		async def work() -> None:
			signal.raise_signal(signal.SIGHUP)

		with pytest.raises(DiedError):
			await stoppable(work())
		assert died_of == [signal.SIGHUP]

	def test_a_signal_outside_the_work_interrupts_it_there(died_of: list[int]) -> None:
		steps: list[str] = []

		def interrupted() -> None:
			with dying_of_signals():
				try:
					signal.raise_signal(signal.SIGTERM)
					raise AssertionError("went on")
				finally:
					steps.append("cleaned up")

		with pytest.raises(DiedError) as died:
			interrupted()
		assert isinstance(died.value.__context__, StoppedBy)
		assert steps == ["cleaned up"]
		assert died_of == [signal.SIGTERM]

	def test_work_does_not_start_after_a_signal_that_was_swallowed(died_of: list[int]) -> None:
		async def work() -> None:
			raise AssertionError("started")

		def swallows() -> None:
			with dying_of_signals() as stop:
				with suppress(BaseException):
					signal.raise_signal(signal.SIGTERM)
				asyncio.run(stop.cancelling(work()))

		with pytest.raises(DiedError) as died:
			swallows()
		assert isinstance(died.value.__context__, StoppedBy)
		assert died_of == [signal.SIGTERM]

	def test_a_signal_lets_a_cleanup_that_is_under_way_end(died_of: list[int]) -> None:
		steps: list[str] = []

		def cleans_up() -> None:
			with dying_of_signals() as stop:
				stop.hold()
				signal.raise_signal(signal.SIGTERM)
				steps.append("cleaned up")

		with pytest.raises(DiedError):
			cleans_up()
		assert (steps, died_of) == (["cleaned up"], [signal.SIGTERM])

	def test_a_signal_while_the_handlers_are_put_back_still_counts(
		monkeypatch: pytest.MonkeyPatch, died_of: list[int]
	) -> None:
		real_signal = signal.signal
		inherited = signal.getsignal(signal.SIGTERM)

		def signalled_meanwhile(signum: int, handler: Any) -> Any:
			if (signum, handler) == (signal.SIGTERM, inherited):
				signal.raise_signal(signal.SIGINT)
			return real_signal(signum, handler)

		def ends() -> None:
			with dying_of_signals():
				monkeypatch.setattr(signal, "signal", signalled_meanwhile)

		with pytest.raises(DiedError):
			ends()
		assert died_of == [signal.SIGINT]

	async def test_a_signal_kills_the_tasks_even_when_a_call_blocks_the_event_loop(
		monkeypatch: pytest.MonkeyPatch, tmp_path: Path, leaf_line: LeafLine, died_of: list[int]
	) -> None:
		monkeypatch.setattr(stop_module, "STOP_DEADLINE_S", 0.05)
		leaf_line.write_leaf(tmp_path)
		running = asyncio.ensure_future(
			run(Task(("sh", "-c", "python leaf.py & wait")), interactive=False, base=tmp_path)
		)
		leaf = await leaf_line.started()

		async def work() -> None:
			signal.raise_signal(signal.SIGTERM)
			time.sleep(30)  # noqa: ASYNC251  # the call that blocks

		with pytest.raises(DiedError):
			await stoppable(work())
		await leaf.closed()
		assert (await running).returncode == 1

	async def test_a_signal_spares_what_a_finished_stage_of_a_pipe_left_running(
		tmp_path: Path, leaf_line: LeafLine, died_of: list[int]
	) -> None:
		leaf_line.write_leaf(tmp_path)
		server = Task(("sh", "-c", "python leaf.py </dev/null >/dev/null 2>&1 & exit 0"))
		stopped_later = Task(("sh", "-c", "cat; python leaf.py"))
		noticing = NoticesTheCompletionOfTheFirstLeaf(asyncio.Event())
		stopping = asyncio.ensure_future(
			stoppable(
				run(Pipe(server, stopped_later), (noticing,), interactive=False, base=tmp_path)
			)
		)
		leaves = [await leaf_line.started() for _ in range(2)]
		await asyncio.wait_for(noticing.finished.wait(), 30)
		signal.raise_signal(signal.SIGTERM)
		with pytest.raises(DiedError):
			await stopping
		assert sorted([await leaf.answers() for leaf in leaves]) == [False, True]
		assert died_of == [signal.SIGTERM]

	async def test_a_signal_while_a_later_stage_starts_spares_what_a_finished_stage_left_running(
		tmp_path: Path,
		leaf_line: LeafLine,
		died_of: list[int],
		once_the_first_stage_ended: Callable[[Callable[[], Awaitable[None]]], None],
	) -> None:
		leaf_line.write_leaf(tmp_path)
		starting = asyncio.Event()

		async def start_forever() -> None:
			starting.set()
			await asyncio.Event().wait()

		once_the_first_stage_ended(start_forever)
		server = Task(("sh", "-c", "python leaf.py </dev/null >/dev/null 2>&1 & exit 0"))
		stopping = asyncio.ensure_future(
			stoppable(run(Pipe(server, Task("true")), interactive=False, base=tmp_path))
		)
		leaf = await leaf_line.started()
		await asyncio.wait_for(starting.wait(), 30)
		signal.raise_signal(signal.SIGTERM)
		with pytest.raises(DiedError):
			await stopping
		assert await leaf.answers()
		assert died_of == [signal.SIGTERM]

	async def test_a_call_that_blocks_the_event_loop_holds_a_stop_up_only_until_the_deadline(
		monkeypatch: pytest.MonkeyPatch, died_of: list[int]
	) -> None:
		monkeypatch.setattr(stop_module, "STOP_DEADLINE_S", 0.05)

		async def work() -> None:
			signal.raise_signal(signal.SIGTERM)
			time.sleep(30)  # noqa: ASYNC251  # the call that blocks

		started = time.monotonic()
		with pytest.raises(DiedError):
			await stoppable(work())
		assert time.monotonic() - started < 25
		assert died_of[0] == signal.SIGTERM

	async def test_work_that_no_signal_stops_returns_and_the_handlers_are_put_back() -> None:
		before = [signal.getsignal(signum) for signum in STOPS]
		during: list[object] = []

		async def work() -> str:
			during.extend(signal.getsignal(signum) for signum in STOPS)
			return "done"

		assert await stoppable(work()) == "done"
		assert not set(during) & set(before)
		assert [signal.getsignal(signum) for signum in STOPS] == before

	async def test_a_cancel_from_elsewhere_stays_a_cancel(died_of: list[int]) -> None:
		stopping = asyncio.ensure_future(stoppable(asyncio.sleep(60)))
		await asyncio.sleep(0)
		stopping.cancel()
		with pytest.raises(asyncio.CancelledError):
			await stopping
		assert died_of == []

	LAUNCH = """\
import os, signal, sys
for name in ("SIGTERM", "SIGHUP", "SIGINT", "SIGQUIT"):
	signal.signal(getattr(signal, name), signal.SIG_IGN if name == sys.argv[1] else signal.SIG_DFL)
os.execv(sys.executable, [sys.executable, "-m", "camas", *sys.argv[2:]])
"""

	@contextmanager
	def camas(
		project: Path, *args: str, ignoring: str = "", stdin: str | None = None
	) -> Generator[subprocess.Popen[str]]:
		temp = project / "tmp"
		temp.mkdir()
		with (
			errors_of(project).open("w") as errors,
			subprocess.Popen(
				[sys.executable, "-c", LAUNCH, ignoring, *args],
				cwd=project,
				env={
					**{
						key: value
						for key, value in os.environ.items()
						if not key.endswith("PROJECT_DIR")
					},
					"TMPDIR": str(temp),
				},
				stdin=subprocess.PIPE,
				stdout=subprocess.PIPE,
				stderr=errors,
				text=True,
			) as process,
		):
			try:
				assert process.stdin is not None
				if stdin is not None:
					process.stdin.write(stdin)
					process.stdin.close()
				yield process
			finally:
				process.kill()

	def errors_of(project: Path) -> Path:
		return project / "tmp" / "errors"

	async def ended(process: subprocess.Popen[str]) -> int:
		return await asyncio.to_thread(process.wait, 60)

	def write_tasks(project: Path, leaf: str) -> None:
		(project / "tasks.py").write_text(
			"from camas import Claude, Config, Pipe, Task\n"
			f"leaf = {leaf}\n"
			"_ = Config(agent=Claude(fix=leaf, check=leaf))\n"
		)

	BEHIND_A_SHELL = "Task(('sh', '-c', 'python leaf.py & wait'))"

	@pytest.mark.parametrize("signum", STOPS)
	async def test_a_stopped_gate_dies_of_the_signal_and_leaves_nothing(
		tmp_path: Path, leaf_line: LeafLine, signum: signal.Signals
	) -> None:
		leaf_line.write_leaf(tmp_path)
		write_tasks(tmp_path, BEHIND_A_SHELL)
		with camas(tmp_path, "mcp", "gate", stdin="") as gate:
			leaf = await leaf_line.started()
			gate.send_signal(signum)
			await leaf.closed()
			assert await ended(gate) == -signum

	async def test_a_signal_that_camas_inherited_as_ignored_stays_ignored(
		tmp_path: Path, leaf_line: LeafLine
	) -> None:
		leaf_line.write_leaf(tmp_path)
		write_tasks(tmp_path, BEHIND_A_SHELL)
		with camas(tmp_path, "mcp", "gate", ignoring="SIGHUP", stdin="") as gate:
			leaf = await leaf_line.started()
			gate.send_signal(signal.SIGHUP)
			assert await leaf.answers()
			assert gate.stdout is not None
			assert json.loads(await asyncio.to_thread(gate.stdout.read))["decision"] == "continue"
			assert await ended(gate) == 0

	STOP_EVENT = json.dumps({"hook_event_name": "Stop", "session_id": "s-1", "prompt_id": "p-1"})

	def mark_of_the_fix(project: Path) -> str:
		return (project / "tmp" / settled_marker("s-1").name).read_text()

	async def test_a_stopped_fix_leaves_nothing_and_says_that_it_is_over(
		tmp_path: Path, leaf_line: LeafLine
	) -> None:
		leaf_line.write_leaf(tmp_path)
		write_tasks(tmp_path, BEHIND_A_SHELL)
		with camas(tmp_path, "mcp", "fix", stdin=STOP_EVENT) as fix:
			leaf = await leaf_line.started()
			assert mark_of_the_fix(tmp_path) == "p-1 settling"
			fix.send_signal(signal.SIGTERM)
			await leaf.closed()
			assert await ended(fix) == -signal.SIGTERM
		assert mark_of_the_fix(tmp_path) == "p-1"

	def write_tasks_that_a_detached_program_holds_open(project: Path) -> None:
		"""A stop still waits for them after it has killed what it can. The second stage runs only
		once camas reads the output of the first, so a stop from then on has something to wait for."""
		(project / "detached.py").write_text(
			"import os, runpy; os.setsid(); runpy.run_path('leaf.py')"
		)
		write_tasks(
			project,
			"Pipe("
			"Task(('sh', '-c', 'python detached.py & python leaf.py & wait')), "
			"Task(('python', 'leaf.py')))",
		)

	async def test_a_second_signal_does_not_cut_a_cleanup_short(
		tmp_path: Path, leaf_line: LeafLine
	) -> None:
		leaf_line.write_leaf(tmp_path)
		write_tasks_that_a_detached_program_holds_open(tmp_path)
		with camas(tmp_path, "mcp", "fix", stdin=STOP_EVENT) as fix:
			leaves = [await leaf_line.started() for _ in range(3)]
			fix.send_signal(signal.SIGINT)
			await asyncio.sleep(0.1)
			fix.send_signal(signal.SIGTERM)
			assert await ended(fix) == -signal.SIGINT
		errors = errors_of(tmp_path).read_text()
		assert {
			"still running": sorted([await leaf.answers() for leaf in leaves]),
			"waited to the limit": "output reader(s) still open after 1.0s" in errors,
			"mark": mark_of_the_fix(tmp_path),
		} == {
			"still running": [False, False, True],
			"waited to the limit": True,
			"mark": "p-1",
		}, errors

	async def test_a_fix_stopped_before_its_tasks_start_says_that_it_is_over(
		tmp_path: Path, wait_until: Callable[[Callable[[], bool], float], Awaitable[None]]
	) -> None:
		(tmp_path / "tasks.py").write_text(
			"import pathlib, time\npathlib.Path('loading').touch()\ntime.sleep(60)\n"
		)
		with camas(tmp_path, "mcp", "fix", stdin=STOP_EVENT) as fix:
			await wait_until((tmp_path / "loading").exists, 60)
			fix.send_signal(signal.SIGTERM)
			assert await ended(fix) == -signal.SIGTERM
		assert mark_of_the_fix(tmp_path) == "p-1"

	async def test_the_tasks_of_a_fix_read_nothing(tmp_path: Path) -> None:
		is_null = "os.fstat(0).st_rdev == os.stat(os.devnull).st_rdev"
		write_tasks(
			tmp_path,
			f"Task(('python', '-c', \"import os, pathlib; pathlib.Path('read').write_text(str({is_null}))\"))",
		)
		with camas(tmp_path, "mcp", "fix", stdin="") as fix:
			assert await ended(fix) == 0
		assert (tmp_path / "read").read_text() == "True"

	def ask(server: subprocess.Popen[str], method: str, **message: Any) -> None:
		assert server.stdin is not None
		server.stdin.write(f"{json.dumps({'jsonrpc': '2.0', 'method': method, **message})}\n")
		server.stdin.flush()

	async def answer(server: subprocess.Popen[str], request: int) -> dict[str, Any]:
		assert server.stdout is not None
		while line := await asyncio.wait_for(asyncio.to_thread(server.stdout.readline), 60):
			message: dict[str, Any] = json.loads(line)
			if message.get("id") == request:
				return message
		raise AssertionError("the server ended")

	async def start_server(server: subprocess.Popen[str]) -> None:
		client: dict[str, object] = {"protocolVersion": "2025-06-18", "capabilities": {}}
		ask(
			server,
			"initialize",
			id=1,
			params={**client, "clientInfo": {"name": "test", "version": "0"}},
		)
		await answer(server, 1)
		ask(server, "notifications/initialized")

	def run_leaf(server: subprocess.Popen[str], request: int) -> None:
		ask(
			server,
			"tools/call",
			id=request,
			params={"name": "camas_run", "arguments": {"task": "leaf"}},
		)

	async def test_a_server_outlives_a_cancelled_call_and_dies_of_a_signal(
		tmp_path: Path, leaf_line: LeafLine
	) -> None:
		leaf_line.write_leaf(tmp_path)
		write_tasks(tmp_path, BEHIND_A_SHELL)
		with camas(tmp_path, "mcp") as server:
			await start_server(server)
			run_leaf(server, 2)
			cancelled = await leaf_line.started()
			ask(server, "notifications/cancelled", params={"requestId": 2})
			await cancelled.closed()
			run_leaf(server, 3)
			answered = await leaf_line.started()
			assert await answered.answers()
			assert not (await answer(server, 3))["result"]["isError"]
			run_leaf(server, 4)
			stopped = await leaf_line.started()
			server.send_signal(signal.SIGTERM)
			await stopped.closed()
			assert await ended(server) == -signal.SIGTERM

	async def test_a_server_dies_of_the_first_of_two_signals(
		tmp_path: Path, leaf_line: LeafLine
	) -> None:
		"""Claude Code sends SIGINT and, 0.1 s later, SIGTERM."""
		leaf_line.write_leaf(tmp_path)
		write_tasks_that_a_detached_program_holds_open(tmp_path)
		with camas(tmp_path, "mcp") as server:
			await start_server(server)
			run_leaf(server, 2)
			leaves = [await leaf_line.started() for _ in range(3)]
			server.send_signal(signal.SIGINT)
			await asyncio.sleep(0.1)
			server.send_signal(signal.SIGTERM)
			assert await ended(server) == -signal.SIGINT
		assert sorted([await leaf.answers() for leaf in leaves]) == [False, False, True]
