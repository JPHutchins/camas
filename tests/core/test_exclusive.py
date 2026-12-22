# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import errno
import subprocess
import sys
import threading
from typing import TYPE_CHECKING

import pytest

from camas.core.exclusive import exclusive, lock_path

if TYPE_CHECKING:
	from collections.abc import Awaitable, Callable
	from pathlib import Path

HOLD = """
import sys, tempfile, time
from camas.core.exclusive import exclusive
tempfile.tempdir = sys.argv[1]
with exclusive("gate") as held:
	print(held, flush=True)
	time.sleep(60)
"""


@pytest.fixture(autouse=True)
def locks_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	monkeypatch.setattr("camas.core.exclusive.tempfile.tempdir", str(tmp_path))
	return tmp_path


def is_free(name: str) -> bool:
	with exclusive(name) as held:
		return held


async def test_a_lock_is_refused_while_another_process_holds_it_and_granted_once_it_is_killed(
	locks_in: Path, wait_until: Callable[[Callable[[], bool], float], Awaitable[None]]
) -> None:
	with subprocess.Popen(  # noqa: ASYNC220
		[sys.executable, "-c", HOLD, str(locks_in)], stdout=subprocess.PIPE, text=True
	) as holder:
		try:
			assert holder.stdout is not None
			assert holder.stdout.readline() == "True\n"
			assert not is_free("gate")
			assert is_free("another gate")
		finally:
			holder.kill()
	await wait_until(lambda: is_free("gate"), 10.0)


def test_a_lock_is_waited_for_until_the_limit(locks_in: Path) -> None:
	with subprocess.Popen(
		[sys.executable, "-c", HOLD, str(locks_in)], stdout=subprocess.PIPE, text=True
	) as holder:
		try:
			assert holder.stdout is not None
			assert holder.stdout.readline() == "True\n"
			with exclusive("gate", wait_s=0.05, poll_s=0.01) as held:
				assert not held
			threading.Timer(0.2, holder.kill).start()
			with exclusive("gate", wait_s=30, poll_s=0.01) as held:
				assert held
				assert holder.wait(timeout=10) != 0
		finally:
			holder.kill()


def test_a_lock_is_released_when_its_context_ends() -> None:
	with exclusive("gate") as held:
		assert held
		assert not is_free("gate")
	assert is_free("gate")


def test_a_lock_file_that_cannot_be_opened_blocks_nothing() -> None:
	lock_path("gate").mkdir()
	assert is_free("gate")


@pytest.mark.parametrize(
	("refusal", "free"), [(errno.EINVAL, True), (errno.EPERM, True), (errno.EACCES, False)]
)
def test_only_a_filesystem_without_locks_blocks_nothing(
	monkeypatch: pytest.MonkeyPatch, refusal: int, free: bool
) -> None:
	def refused(*args: object) -> None:
		raise OSError(refusal, "refused")

	monkeypatch.setattr("msvcrt.locking" if sys.platform == "win32" else "fcntl.flock", refused)
	assert is_free("gate") is free
