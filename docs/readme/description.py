# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from pathlib import Path
from typing import Final

from .source import Unresolved

if sys.version_info >= (3, 11):
	import tomllib
else:  # pragma: no cover
	import tomli as tomllib

PYPROJECT: Final = Path("pyproject.toml")


def description_section() -> tuple[str, ...] | Unresolved:
	if not PYPROJECT.is_file():
		return Unresolved(f"no file {PYPROJECT.as_posix()!r}")
	try:
		pyproject = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
	except tomllib.TOMLDecodeError as error:
		return Unresolved(f"invalid TOML in {PYPROJECT.as_posix()}: {error}")
	match pyproject:
		case {"project": {"description": str(description)}}:
			return (description,)
		case _:
			return Unresolved(f"no project.description in {PYPROJECT.as_posix()}")
