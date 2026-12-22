# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import hashlib
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from typing import IO, TYPE_CHECKING, Final

from .file_lock import lock_before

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
		yield lock_before(time.monotonic() + wait_s, handle, exclusive=True, poll_s=poll_s)


def lock_path(name: str) -> Path:
	digest: Final = hashlib.sha256(name.encode("utf-8", "surrogateescape")).hexdigest()[:16]
	return Path(tempfile.gettempdir()) / f"camas-lock-{digest}"


def open_lock(path: Path) -> IO[bytes] | None:
	try:
		return path.open("ab")
	except OSError:
		return None
