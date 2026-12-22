# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import hashlib
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final

if TYPE_CHECKING:
	from collections.abc import Generator


@contextmanager
def exclusive(name: str, *, wait_s: float = 0.0, poll_s: float = 0.1) -> Generator[bool]:
	"""Yield whether this context got the machine-wide lock `name` within `wait_s`."""
	handle: Final = open_lock(lock_path(name))
	if handle is None:
		yield True
		return
	with handle:
		yield lock_before(time.monotonic() + wait_s, handle, poll_s)


def lock_before(deadline: float, handle: IO[bytes], poll_s: float) -> bool:
	while not (held := try_lock(handle)) and time.monotonic() < deadline:
		time.sleep(poll_s)
	return held


def lock_path(name: str) -> Path:
	digest: Final = hashlib.sha256(name.encode("utf-8", "surrogateescape")).hexdigest()[:16]
	return Path(tempfile.gettempdir()) / f"camas-lock-{digest}"


def open_lock(path: Path) -> IO[bytes] | None:
	try:
		return path.open("ab")
	except OSError:
		return None


if sys.platform != "win32":
	import fcntl

	def try_lock(handle: IO[bytes]) -> bool:
		try:
			fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
		except BlockingIOError:
			return False
		except OSError:
			return True
		return True

else:  # pragma: no cover
	import msvcrt

	def try_lock(handle: IO[bytes]) -> bool:
		try:
			msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
		except OSError:
			return False
		return True
