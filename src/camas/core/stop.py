# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""End a run without a terminal on a signal."""

from __future__ import annotations

import asyncio
import signal
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, TypeVar

from .attached import RELAYED, die_of
from .unwind import kill_all_running

if TYPE_CHECKING:
	from collections.abc import Coroutine, Generator
	from types import FrameType

_T = TypeVar("_T")

STOP_DEADLINE_S: Final = 5.0


async def stoppable(work: Coroutine[Any, Any, _T]) -> _T:
	with dying_of_signals() as stop:
		return await stop.cancelling(work)


@contextmanager
def dying_of_signals() -> Generator[Stop]:
	stop: Final = Stop()
	previous: Final = {
		signum: handler
		for signum in reversed(STOPS)
		if (handler := signal.getsignal(signum)) is not signal.SIG_IGN
	}
	try:
		for signum in previous:
			signal.signal(signum, stop.land)
		yield stop
	finally:
		stop.hold()
		try:
			stop.die_if_landed()
		finally:
			for signum, handler in previous.items():
				signal.signal(signum, handler if handler is not None else signal.SIG_DFL)
		stop.die_if_landed()


class StoppedBy(BaseException):
	def __init__(self, signum: int) -> None:
		super().__init__(signum)
		self.signum: Final = signum


@dataclass(slots=True)
class Stop:
	signum: int | None = None
	work: asyncio.Future[Any] | None = None
	held: bool = False

	def land(self, signum: int, _frame: FrameType | None) -> None:
		if self.signum is not None:
			return
		self.signum = signum
		kill_all_running()
		die_by_the_deadline(signum)
		if self.work is not None:
			self.work.get_loop().call_soon_threadsafe(
				self.work.cancel
			)  # zuban: ignore[call-arg] # zuban drops Task.cancel's optional msg
		elif not self.held:
			raise StoppedBy(signum)

	def hold(self) -> None:
		"""Let a signal that lands from now on wait for the end of the cleanup."""
		self.held = True

	def die_if_landed(self) -> None:
		if self.signum is not None:
			die_of(self.signum)

	async def cancelling(self, work: Coroutine[Any, Any, _T]) -> _T:
		"""
		Raises:
			StoppedBy: when a signal landed before the work started.
		"""
		if self.signum is not None:
			work.close()
			raise StoppedBy(self.signum)
		task = asyncio.ensure_future(work)
		self.work = task
		try:
			return await task
		finally:
			self.work = None


if sys.platform == "win32":  # pragma: no cover
	STOPS: Final[tuple[int, ...]] = ()

	def die_by_the_deadline(signum: int) -> None: ...

else:
	STOPS: Final = RELAYED

	def die_by_the_deadline(signum: int) -> None:
		"""An alarm also interrupts a call that blocks the event loop."""
		signal.signal(signal.SIGALRM, lambda _signum, _frame: die_of(signum))
		signal.setitimer(signal.ITIMER_REAL, STOP_DEADLINE_S)
