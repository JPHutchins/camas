# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Children to signal: fakes that record it, and real ones that exit on demand."""

from __future__ import annotations

import asyncio
import os
import sys
from contextlib import suppress
from itertools import count
from typing import TYPE_CHECKING, Final, NamedTuple
from weakref import WeakValueDictionary

from camas.v0.leaf_state import Completed

if TYPE_CHECKING:
	from collections.abc import Sequence
	from pathlib import Path

	from camas.core.unwind import Signalable
	from camas.v0.leaf_state import LeafState
	from camas.v0.task import TaskNode

_PIDS_ABOVE_ANY_SYSTEMS_LIMIT: Final = count(2**30)

fakes_by_pid: Final[WeakValueDictionary[int, FakeChild]] = WeakValueDictionary()


class FakeChild:
	stdout: asyncio.StreamReader | None = None
	stderr: asyncio.StreamReader | None = None

	def __init__(
		self, returncode: int | None = None, *, looked_up: type[OSError] | None = None
	) -> None:
		self.pid = next(_PIDS_ABOVE_ANY_SYSTEMS_LIMIT)
		self.returncode = returncode
		self.signals: list[int] = []
		self.group_signals: list[int] = []
		self.looked_up = looked_up
		fakes_by_pid[self.pid] = self

	def send_signal(self, sig: int, /) -> None:
		self.signals.append(sig)

	def signal_group(self, sig: int, /) -> None:
		self.group_signals.append(sig)

	def be_looked_up(self) -> None:
		if self.looked_up is not None:
			raise self.looked_up

	async def wait(self) -> int:
		if self.returncode is None:
			raise AssertionError("this child never exits: give it a returncode or its own wait")
		return self.returncode


class LeafConnection(NamedTuple):
	reader: asyncio.StreamReader
	writer: asyncio.StreamWriter

	def release(self) -> None:
		self.writer.write(b"x")

	async def answers(self) -> bool:
		self.release()
		with suppress(ConnectionError):
			return await asyncio.wait_for(self.reader.read(1), 15) == b"x"
		return False  # pragma: no cover  # only a killed leaf's connection is reset

	async def closed(self) -> None:
		with suppress(ConnectionError):
			assert await asyncio.wait_for(self.reader.read(), 15) == b""


class LeafLine(NamedTuple):
	"""Each leaf running ``write_leaf``'s script holds a connection open until it is released or
	dies, which tells a test on any platform when a leaf runs and when it is gone."""

	port: int
	connections: asyncio.Queue[LeafConnection]

	def write_leaf(self, project: Path) -> None:
		(project / "leaf.py").write_text(
			"import socket\n"
			f"with socket.create_connection(('127.0.0.1', {self.port})) as line:\n"
			"\tline.sendall(line.recv(1))\n"
		)

	async def started(self) -> LeafConnection:
		return await asyncio.wait_for(self.connections.get(), 30)


class NoticesTheCompletionOfTheFirstLeaf(NamedTuple):
	finished: asyncio.Event

	async def setup(self, task: TaskNode) -> None:
		return None

	async def on_event(self, event: object, states: Sequence[LeafState], ctx: None) -> None:
		if isinstance(states[0], Completed):
			self.finished.set()

	async def teardown(self, ctxs: tuple[None, ...]) -> None:
		pass


def exits_when_told(may_exit: Path, returncode: int) -> tuple[str, ...]:
	return (
		"python",
		"-c",
		"import pathlib, sys, time\n"
		"while not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.01)\n"
		"raise SystemExit(int(sys.argv[2]))",
		str(may_exit),
		str(returncode),
	)


if sys.platform == "linux":  # pragma: no branch

	def exit_unseen_by_the_loop(proc: Signalable, may_exit: Path) -> None:
		may_exit.touch()
		with suppress(ChildProcessError):
			os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
		assert proc.returncode is None
