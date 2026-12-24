# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A task without a terminal has a session of its own, so a stop reaches all that it started."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, Any, NoReturn, cast

import pytest

from camas import Pipe, Sequential, Task
from camas.core import unwind as unwind_module
from camas.core.execution import run
from camas.core.unwind import (
	KILL_DEATH_RC,
	KILL_SIGNAL,
	OwnSession,
	Settled,
	in_own_session,
	settle,
	unwind,
)
from camas.v0.completion import Finished

from ..children import FakeChild, NoticesTheCompletionOfTheFirstLeaf

if TYPE_CHECKING:
	from collections.abc import Awaitable, Callable
	from pathlib import Path

	from camas.v0.task import TaskNode

	from ..children import LeafConnection, LeafLine

pytestmark = pytest.mark.skipif(
	sys.platform == "win32", reason="camas starts no sessions on Windows"
)

DRAIN = Task(("python", "-c", "import sys; sys.stdin.read()"))

SERVER = Task(("sh", "-c", "python leaf.py </dev/null >/dev/null 2>&1 & exit 0"))


def fake_session(child: FakeChild) -> OwnSession:
	return OwnSession(cast("asyncio.subprocess.Process", child))


@pytest.mark.parametrize("interactive", [True, False])
async def test_only_a_task_without_a_terminal_has_a_session_of_its_own(interactive: bool) -> None:
	report = Task(
		(
			"python",
			"-c",
			"import os; "
			"print(os.getsid(0) == os.getpid(), os.getsid(0) == os.getsid(os.getppid()))",
		)
	)
	(ran,) = (await run(report, interactive=interactive)).results
	assert isinstance(ran.completion, Finished)
	leads, shares_ours = b"".join(ran.completion.output).split()
	assert (leads == b"True", shares_ours == b"True") == (not interactive, interactive)


@pytest.mark.parametrize(
	"behind_a_shell",
	[
		pytest.param("python leaf.py & wait", id="waited-for"),
		pytest.param("python leaf.py & exit 0", id="holding-the-output-of-an-exited-shell"),
	],
)
@pytest.mark.parametrize("piped", [False, True])
async def test_a_stop_reaches_what_a_task_started(
	tmp_path: Path, leaf_line: LeafLine, behind_a_shell: str, piped: bool
) -> None:
	leaf_line.write_leaf(tmp_path)
	task = Task(("sh", "-c", behind_a_shell))
	running = asyncio.ensure_future(
		run(Pipe(task, DRAIN) if piped else task, interactive=False, base=tmp_path)
	)
	leaf = await leaf_line.started()
	assert running.cancel()
	with pytest.raises(asyncio.CancelledError):
		await running
	await leaf.closed()


@pytest.mark.parametrize("compose", [Sequential, Pipe])
async def test_a_stop_spares_what_a_finished_task_left_running(
	tmp_path: Path, leaf_line: LeafLine, compose: type[Sequential | Pipe]
) -> None:
	leaf_line.write_leaf(tmp_path)
	stopped_later = Task(("sh", "-c", "cat; python leaf.py"))
	node: TaskNode = compose(SERVER, stopped_later)
	noticing = NoticesTheCompletionOfTheFirstLeaf(asyncio.Event())
	running = asyncio.ensure_future(run(node, (noticing,), interactive=False, base=tmp_path))
	leaves = [await leaf_line.started() for _ in range(2)]
	await asyncio.wait_for(noticing.finished.wait(), 30)
	assert running.cancel()
	with pytest.raises(asyncio.CancelledError):
		await running
	assert sorted([await leaf.answers() for leaf in leaves]) == [False, True]


async def test_a_pipe_that_cannot_start_spares_what_a_finished_stage_left_running(
	tmp_path: Path,
	leaf_line: LeafLine,
	once_the_first_stage_ended: Callable[[Callable[[], Awaitable[None]]], None],
) -> None:
	leaf_line.write_leaf(tmp_path)
	leaves: list[LeafConnection] = []

	async def leaf_started() -> None:
		leaves.append(await leaf_line.started())

	once_the_first_stage_ended(leaf_started)
	first, _ = (
		await run(Pipe(SERVER, Task("no-such-cmd-xyz")), interactive=False, base=tmp_path)
	).results
	assert isinstance(first.completion, Finished)
	assert await leaves[0].answers()


async def test_a_stop_while_a_later_stage_starts_spares_what_a_finished_stage_left_running(
	tmp_path: Path,
	leaf_line: LeafLine,
	once_the_first_stage_ended: Callable[[Callable[[], Awaitable[None]]], None],
) -> None:
	leaf_line.write_leaf(tmp_path)
	starting = asyncio.Event()

	async def start_forever() -> None:
		starting.set()
		await asyncio.Event().wait()

	once_the_first_stage_ended(start_forever)
	running = asyncio.ensure_future(run(Pipe(SERVER, DRAIN), interactive=False, base=tmp_path))
	leaf = await leaf_line.started()
	await asyncio.wait_for(starting.wait(), 30)
	assert running.cancel()
	with pytest.raises(asyncio.CancelledError):
		await running
	assert await leaf.answers()


async def test_a_stop_during_the_spawn_reaches_what_the_task_started(
	monkeypatch: pytest.MonkeyPatch, tmp_path: Path, leaf_line: LeafLine
) -> None:
	leaf_line.write_leaf(tmp_path)
	real_spawn = asyncio.create_subprocess_exec
	spawned = asyncio.Event()
	may_return = asyncio.Event()

	async def held_spawn(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
		proc = await real_spawn(*args, **kwargs)
		spawned.set()
		await may_return.wait()
		return proc

	monkeypatch.setattr(asyncio, "create_subprocess_exec", held_spawn)
	running = asyncio.ensure_future(
		run(Task(("sh", "-c", "python leaf.py & wait")), interactive=False, base=tmp_path)
	)
	leaf = await leaf_line.started()
	assert spawned.is_set()
	assert running.cancel()
	await asyncio.sleep(0)
	may_return.set()
	with pytest.raises(asyncio.CancelledError):
		await running
	await leaf.closed()


async def test_a_spawn_that_never_ends_holds_a_stop_up_only_until_the_deadline(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr(unwind_module, "OWN_SESSION_UNWIND_TIMEOUT_S", 0.05)
	cancelled = asyncio.Event()

	async def endless() -> asyncio.subprocess.Process:
		try:
			await asyncio.Event().wait()
			raise AssertionError("unreachable")
		finally:
			cancelled.set()

	starting = asyncio.ensure_future(in_own_session(endless()))
	await asyncio.sleep(0)
	starting.cancel()
	with pytest.raises(asyncio.CancelledError):
		await asyncio.wait_for(starting, 10)
	await asyncio.wait_for(cancelled.wait(), 10)


async def test_a_stop_wins_over_a_spawn_that_fails() -> None:
	may_fail = asyncio.Event()

	async def failing() -> NoReturn:
		await may_fail.wait()
		raise FileNotFoundError

	starting = asyncio.ensure_future(in_own_session(failing()))
	await asyncio.sleep(0)
	starting.cancel()
	may_fail.set()
	with pytest.raises(asyncio.CancelledError):
		await starting


@pytest.mark.usefixtures("fakes_get_their_signals")
@pytest.mark.parametrize(
	("child", "signalled"),
	[
		pytest.param(FakeChild(looked_up=None), True, id="running"),
		pytest.param(FakeChild(0, looked_up=ProcessLookupError), True, id="exited"),
		pytest.param(FakeChild(0, looked_up=None), False, id="pid-reused"),
		pytest.param(FakeChild(0, looked_up=PermissionError), False, id="pid-reused-by-a-user"),
	],
)
def test_a_group_is_signalled_unless_its_id_went_to_another_process(
	child: FakeChild, signalled: bool
) -> None:
	unwind_module.signal_child(fake_session(child), KILL_SIGNAL)
	assert (child.group_signals, child.signals) == ([KILL_SIGNAL] if signalled else [], [])


@pytest.mark.usefixtures("fakes_get_their_signals")
@pytest.mark.parametrize("own_session", [True, False])
async def test_a_child_in_its_own_session_has_its_own_limit(
	monkeypatch: pytest.MonkeyPatch, own_session: bool
) -> None:
	loop = asyncio.get_running_loop()
	deadlines: list[float] = []

	async def recording_settle(future: asyncio.Future[Any], deadline: float) -> Settled:
		deadlines.append(deadline)
		return await settle(future, deadline)

	monkeypatch.setattr(unwind_module, "settle", recording_settle)
	monkeypatch.setattr(unwind_module, "OWN_SESSION_UNWIND_TIMEOUT_S", 1000.0)
	monkeypatch.setattr(unwind_module, "UNWIND_TIMEOUT_S", 3000.0)
	child = FakeChild(KILL_DEATH_RC, looked_up=ProcessLookupError)
	called = loop.time()
	await unwind({0: fake_session(child) if own_session else child}, ())
	(limit,) = (deadline - called for deadline in deadlines)
	assert (limit < 2000) is own_session
