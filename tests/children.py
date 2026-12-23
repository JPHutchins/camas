# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Children to signal: fakes that record it, and real ones that exit on demand."""

from __future__ import annotations

import os
import sys
from contextlib import suppress
from itertools import count
from typing import TYPE_CHECKING, Final
from weakref import WeakValueDictionary

if TYPE_CHECKING:
	import asyncio
	from pathlib import Path

_PIDS_ABOVE_ANY_SYSTEMS_LIMIT: Final = count(2**30)

fakes_by_pid: Final[WeakValueDictionary[int, FakeChild]] = WeakValueDictionary()


class FakeChild:
	def __init__(self, returncode: int | None = None) -> None:
		self.pid = next(_PIDS_ABOVE_ANY_SYSTEMS_LIMIT)
		self.returncode = returncode
		self.signals: list[int] = []
		fakes_by_pid[self.pid] = self

	def send_signal(self, sig: int, /) -> None:
		self.signals.append(sig)

	async def wait(self) -> int:
		return self.returncode or 0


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

	def exit_unseen_by_the_loop(proc: asyncio.subprocess.Process, may_exit: Path) -> None:
		may_exit.touch()
		with suppress(ChildProcessError):
			os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOWAIT)
		assert proc.returncode is None
