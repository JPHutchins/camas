# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import pytest

from .repositories import create_repository

if TYPE_CHECKING:
	from pathlib import Path


@pytest.fixture
def repository(tmp_path: Path) -> Path:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	return create_repository(tmp_path / "main")
