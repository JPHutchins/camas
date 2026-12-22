# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
import time
from typing import IO, Final

WRITER_WAIT_S: Final = 10.0
READER_WAIT_S: Final = 0.5
POLL_S: Final = 0.01


def lock(handle: IO[str], *, exclusive: bool) -> None:
	"""Lock `handle` until it is closed, or go on without a lock where the file system has none.

	Raises:
		TimeoutError: when other processes hold the lock for too long.
	"""
	deadline: Final = time.monotonic() + (WRITER_WAIT_S if exclusive else READER_WAIT_S)
	while not try_lock(handle.fileno(), exclusive=exclusive):
		if time.monotonic() >= deadline:
			raise TimeoutError(f"{handle.name} stayed locked")
		time.sleep(POLL_S)


if sys.platform != "win32":
	import fcntl

	def try_lock(descriptor: int, *, exclusive: bool) -> bool:
		try:
			fcntl.flock(descriptor, (fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH) | fcntl.LOCK_NB)
		except (BlockingIOError, PermissionError):
			return False
		except OSError:
			return True
		return True

else:  # pragma: no cover
	import msvcrt
	import os

	LOCKED_BYTE: Final = 1 << 30
	"""Windows refuses reads and writes of a locked byte, so this one lies past any real data."""

	def try_lock(descriptor: int, *, exclusive: bool) -> bool:
		position: Final = os.lseek(descriptor, 0, os.SEEK_CUR)
		os.lseek(descriptor, LOCKED_BYTE, os.SEEK_SET)
		try:
			msvcrt.locking(descriptor, msvcrt.LK_NBLCK, 1)
		except PermissionError:
			return False
		except OSError:
			return True
		finally:
			os.lseek(descriptor, position, os.SEEK_SET)
		return True
