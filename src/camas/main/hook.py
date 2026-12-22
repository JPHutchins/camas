# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, NoReturn

from .argv import SplitArgv, split_passthrough

if TYPE_CHECKING:
	from collections.abc import Iterable, Sequence


class HookArgv(NamedTuple):
	head: tuple[str, ...]
	paths: tuple[str, ...]


def split_hook(argv: Sequence[str]) -> HookArgv | SplitArgv:
	"""
	>>> split_hook(["hook", "fmt", "a.py", "--", "-b.py"])
	HookArgv(head=('fmt', 'a.py'), paths=('-b.py',))
	>>> split_hook(["fmt", "--", "-v"])
	SplitArgv(head=('fmt',), passthrough=('-v',))
	"""
	return (
		HookArgv(*split_passthrough(argv[1:]))
		if tuple(argv[:1]) == ("hook",)
		else split_passthrough(argv)
	)


def refuse_command(name: str) -> NoReturn:
	print(f"error: {name!r} is a Command: camas hook runs only tasks", file=sys.stderr)
	sys.exit(2)


def from_cwd(paths: Iterable[str]) -> tuple[str, ...]:
	"""
	>>> from_cwd(["a.py", " "]) == (str(Path.cwd() / "a.py"), " ")
	True
	"""
	return tuple(str(Path.cwd() / path) if path.strip() else path for path in paths)
