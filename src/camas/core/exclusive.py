# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import hashlib
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final

if TYPE_CHECKING:
	from collections.abc import Generator


@contextmanager
def exclusive(name: str) -> Generator[bool]:
	"""Yield whether this context holds the machine-wide lock `name`."""
	handle: Final = open_lock(lock_path(name))
	if handle is None:
		yield True
		return
	with handle:
		yield try_lock(handle)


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
