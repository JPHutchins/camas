# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""The folders for run logs and recorded times that `camas mcp init` creates."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Final

from ..core.checkout import checkout_of, main_worktree
from ..core.project import exists
from ..core.timings import ensure_camas_dir
from ..v0.config import DEFAULT_CAMAS_DIR

if TYPE_CHECKING:
	from pathlib import Path


def create_camas_dirs(project: Path) -> str:
	"""What to print about the folders that are new."""
	own: Final = create_camas_dir(project)
	main: Final = main_worktree(project)
	if main is not None:
		return own + create_camas_dir(main)
	checkout: Final = checkout_of(project)
	return (
		f"{own}  recorded times stay in this worktree, since git names no main checkout for it.\n"
		if own and checkout is not None and checkout.linked
		else own
	)


def create_camas_dir(project: Path) -> str:
	camas_dir: Final = project / DEFAULT_CAMAS_DIR
	existed: Final = exists(camas_dir)
	try:
		ensure_camas_dir(camas_dir)
	except OSError as exc:
		print(f"warning: cannot create {camas_dir}: {exc}", file=sys.stderr)
		return ""
	return (
		""
		if existed
		else f"  created {camas_dir} for run logs and timing estimates; delete it to opt out.\n"
	)
