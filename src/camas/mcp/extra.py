# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
import shlex
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ..main.pep723 import camas_requirement_from, has_mcp_extra
from .versions import installed_version_spec, running_version

if TYPE_CHECKING:
	from collections.abc import Sequence


def missing_extra_error(*, claude: bool) -> str:
	return (
		"camas mcp init: requires feature camas[mcp]\n"
		"  Change camas to camas[mcp] where this project lists it (the tasks.py header, or "
		f"pyproject.toml and then `uv sync`),\n  or run `{uvx_init(claude=claude)}`."
	)


def uvx_init(*, claude: bool) -> str:
	return shlex.join(
		(
			"uvx",
			installed_version_spec(running_version() or ""),
			"mcp",
			"init",
			*(("--claude",) if claude else ()),
			"--launcher",
			"uvx",
		)
	)


def extra_installed() -> bool:
	try:
		version("mcp")
	except PackageNotFoundError:
		return False
	return True


def launches_without_extra(argv: Sequence[str], uv_root: Path) -> bool:
	match argv:
		case ["uv", "run", "camas", *_]:
			return locks_without_extra(uv_root / "uv.lock")
		case ["uv", "run", script, *_]:
			requirement = camas_requirement_from(Path.cwd() / script)
			return requirement is not None and not has_mcp_extra(requirement)
		case _:
			return False


def locks_without_extra(lock: Path) -> bool:
	try:
		locked = _LOCKED_NAME_RE.findall(lock.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return False
	return "camas" in locked and "mcp" not in locked


_LOCKED_NAME_RE: Final = re.compile(r'^\[\[package\]\]\nname = "([^"]+)"', re.MULTILINE)
