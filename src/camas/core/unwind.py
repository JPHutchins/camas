# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import os
import signal
import sys
from contextlib import contextmanager, suppress
from typing import TYPE_CHECKING, Any, Final, NamedTuple, NoReturn, Protocol, TypeAlias, TypeVar

from ..v0.completion import Finished, Stopped
from ..v0.leaf_state import Interrupting

if TYPE_CHECKING:
	from collections.abc import Callable, Coroutine, Generator, Iterable, Mapping, Sequence

	from ..v0.completion import Completion
	from ..v0.leaf_state import LeafState

UNWIND_TIMEOUT_S: Final = 5.0

OWN_SESSION_UNWIND_TIMEOUT_S: Final = 1.0

if sys.platform == "win32":  # pragma: no cover
	KILL_SIGNAL: Final = signal.SIGTERM
else:
	KILL_SIGNAL: Final = signal.SIGKILL

KILL_DEATH_RC: Final = -9 if sys.platform != "win32" else 1

ASYNCIO_LOST_RC: Final = 255

_T = TypeVar("_T")


class Signalable(Protocol):
	@property
	def pid(self) -> int: ...

	@property
	def returncode(self) -> int | None: ...

	@property
	def stdout(self) -> asyncio.StreamReader | None: ...

	@property
	def stderr(self) -> asyncio.StreamReader | None: ...

	def send_signal(self, sig: int, /) -> None: ...


_ChildT = TypeVar("_ChildT", bound=Signalable)


class Reapable(Signalable, Protocol):
	async def wait(self) -> int: ...


class OwnSession(NamedTuple):
	proc: asyncio.subprocess.Process

	@property
	def pid(self) -> int:
		return self.proc.pid

	@property
	def returncode(self) -> int | None:
		return self.proc.returncode

	@property
	def stdout(self) -> asyncio.StreamReader | None:
		return self.proc.stdout

	@property
	def stderr(self) -> asyncio.StreamReader | None:
		return self.proc.stderr

	def send_signal(self, sig: int, /) -> None:
		if sys.platform == "win32":  # pragma: no cover
			self.proc.send_signal(sig)
		elif self.returncode is None or not pid_in_use(self.pid):
			os.killpg(self.pid, sig)

	async def wait(self) -> int:
		return await self.proc.wait()


Child: TypeAlias = asyncio.subprocess.Process | OwnSession


async def in_own_session(
	spawning: Coroutine[Any, Any, asyncio.subprocess.Process],
) -> OwnSession:
	"""
	Raises:
		CancelledError: once the group is killed, when the caller is cancelled.
	"""
	spawn: Final = asyncio.ensure_future(spawning)
	try:
		return OwnSession(await asyncio.shield(spawn))
	except asyncio.CancelledError as cancel:
		await settle(spawn, asyncio.get_running_loop().time() + OWN_SESSION_UNWIND_TIMEOUT_S)
		if _reaped(spawn):
			await unwind_failure(cancel, {0: OwnSession(spawn.result())}, ())
		spawn.cancel()
		raise


_RUNNING: Final[list[Callable[[], Iterable[Signalable]]]] = []


@contextmanager
def killed_by_a_signal(running: Callable[[], Iterable[Signalable]]) -> Generator[None]:
	_RUNNING.append(running)
	try:
		yield
	finally:
		_RUNNING.remove(running)


def kill_all_running() -> None:
	for running in tuple(_RUNNING):
		for child in running():
			signal_child(child, KILL_SIGNAL)


def unended(children: Mapping[int, _ChildT]) -> dict[int, _ChildT]:
	return {
		key: child
		for key, child in children.items()
		if child.returncode is None
		or not all(stream is None or stream.at_eof() for stream in (child.stdout, child.stderr))
	}


class Settled(NamedTuple):
	finished: bool
	cancelled: bool


async def settle(future: asyncio.Future[_T], deadline: float) -> Settled:
	loop: Final = asyncio.get_running_loop()
	cancelled = False
	while not future.done() and (remaining := deadline - loop.time()) > 0:
		try:
			await asyncio.wait({future}, timeout=remaining)
		except asyncio.CancelledError:  # noqa: PERF203  # absorbing each cancel is the loop's purpose
			cancelled = True
	if future.done() and not future.cancelled():
		future.exception()
	return Settled(future.done(), cancelled)


async def _settle_each(
	futures: tuple[asyncio.Future[_T], ...], deadline: float
) -> tuple[Settled, ...]:
	outcomes: Final[list[Settled]] = []
	for future in futures:
		outcomes.append(await settle(future, deadline))
	return tuple(outcomes)


def _reaped(reap: asyncio.Future[_T]) -> bool:
	return reap.done() and not reap.cancelled() and reap.exception() is None


class _TornDown(NamedTuple):
	unreaped: frozenset[int]
	cancelled: bool


async def _teardown(
	children: Mapping[int, Reapable],
	tasks: Sequence[asyncio.Future[None]],
	timeout_s: float | None,
	on_killed: Callable[[], None] = lambda: None,
) -> _TornDown:
	patience: Final = patience_with(children) if timeout_s is None else timeout_s
	deadline: Final = asyncio.get_running_loop().time() + patience
	for child in unended(children).values():
		signal_child(child, KILL_SIGNAL)
	on_killed()
	reaps: Final = {key: asyncio.ensure_future(child.wait()) for key, child in children.items()}
	reap_outcomes: Final = await _settle_each(tuple(reaps.values()), deadline)
	task_outcomes: Final = await _settle_each(tuple(tasks), deadline)
	unreaped: Final = frozenset(key for key, reap in reaps.items() if not _reaped(reap))
	lingering: Final = tuple(
		task for task, outcome in zip(tasks, task_outcomes, strict=True) if not outcome.finished
	)
	for key in unreaped:
		reaps[key].cancel()
	for task in lingering:
		task.cancel()
	if unreaped:
		print(
			f"camas: {len(unreaped)} killed child(ren) not reaped within {patience}s; continuing "
			"the unwind — they may still be alive",
			file=sys.stderr,
		)
	if lingering:
		print(
			f"camas: {len(lingering)} output reader(s) still open after {patience}s (a "
			"grandchild holding the pipe?); dropping their unread tail",
			file=sys.stderr,
		)
	return _TornDown(
		unreaped, any(outcome.cancelled for outcome in (*reap_outcomes, *task_outcomes))
	)


def patience_with(children: Mapping[int, Reapable]) -> float:
	return (
		OWN_SESSION_UNWIND_TIMEOUT_S
		if any(isinstance(child, OwnSession) for child in children.values())
		else UNWIND_TIMEOUT_S
	)


def pid_in_use(pid: int) -> bool:
	try:
		os.kill(pid, 0)
	except ProcessLookupError:
		return False
	except PermissionError:
		return True
	return True


def signal_child(child: Signalable, sig: signal.Signals) -> None:
	if child.returncode is not None and not isinstance(child, OwnSession):
		return
	with suppress(OSError, ValueError):
		if isinstance(child, OwnSession) or sys.platform == "win32":
			child.send_signal(sig)
		else:
			os.kill(child.pid, sig)


async def unwind(
	children: Mapping[int, Reapable],
	tasks: Sequence[asyncio.Future[None]],
	timeout_s: float | None = None,
	on_killed: Callable[[], None] = lambda: None,
) -> frozenset[int]:
	torn_down: Final = await _teardown(children, tasks, timeout_s, on_killed)
	if torn_down.cancelled:
		raise asyncio.CancelledError
	return torn_down.unreaped


async def unwind_failure(
	cause: BaseException,
	children: Mapping[int, Reapable],
	tasks: Sequence[asyncio.Future[None]],
	timeout_s: float | None = None,
) -> NoReturn:
	torn_down: Final = await _teardown(children, tasks, timeout_s)
	if torn_down.cancelled and isinstance(cause, Exception):
		raise asyncio.CancelledError from cause
	raise cause


def unwound_completion(
	state: LeafState, rc: int, elapsed: float, output: Sequence[bytes], *, exit_seen: bool
) -> Completion:
	return (
		exit_completion(state, rc, elapsed, output)
		if exit_seen or proves_own_exit(rc)
		else Stopped(rc, elapsed, tuple(output))
	)


def exit_completion(
	state: LeafState, rc: int, elapsed: float, output: Sequence[bytes]
) -> Completion:
	return (
		Stopped(rc, elapsed, tuple(output))
		if isinstance(state, Interrupting)
		else Finished(rc, elapsed, tuple(output))
	)


def proves_own_exit(rc: int) -> bool:
	"""
	>>> proves_own_exit(0), proves_own_exit(3)
	(True, True)
	>>> proves_own_exit(KILL_DEATH_RC), proves_own_exit(-13), proves_own_exit(ASYNCIO_LOST_RC)
	(False, False, False)
	"""
	return rc >= 0 and rc not in (KILL_DEATH_RC, ASYNCIO_LOST_RC)


def unwound_rc(unreaped: frozenset[int], leaf_index: int, returncode: int | None) -> int:
	"""
	>>> unwound_rc(frozenset({1}), 1, None) == KILL_DEATH_RC
	True
	>>> unwound_rc(frozenset(), 0, 3)
	3
	"""
	return KILL_DEATH_RC if leaf_index in unreaped else (returncode or 0)
