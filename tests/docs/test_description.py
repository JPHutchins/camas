# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""The `description` directive: the project's description in pyproject.toml, as a line of prose."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from docs.readme import main
from docs.readme.template import referenced

if TYPE_CHECKING:
	from collections.abc import Callable

DIRECTIVE = "<!-- GENERATED: description -->\n"


def test_the_description_is_the_one_in_pyproject(
	project: Path, generated: Callable[[str], tuple[str, ...]]
) -> None:
	(project / "pyproject.toml").write_text(
		'[project]\ndescription = "Runs café tasks."\n', encoding="utf-8"
	)
	assert generated("description") == ("Runs café tasks.",)


def test_pyproject_is_an_input() -> None:
	assert referenced(DIRECTIVE) == (Path("pyproject.toml"),)


@pytest.mark.parametrize(
	("pyproject", "error"),
	[
		(None, r"no file 'pyproject\.toml'"),
		("[project]\n", r"no project\.description in pyproject\.toml"),
		('[project]\ndescription = "half\n', r"invalid TOML in pyproject\.toml: .+"),
	],
)
def test_an_unreadable_description_stops_the_generation(
	project: Path,
	template: Callable[[str], None],
	capsys: pytest.CaptureFixture[str],
	pyproject: str | None,
	error: str,
) -> None:
	if pyproject is not None:
		(project / "pyproject.toml").write_text(pyproject, encoding="utf-8")
	template(DIRECTIVE)
	assert main([]) == 2
	assert re.fullmatch(rf"docs/README\.in\.md:1: {error}\n", capsys.readouterr().err)
	assert not (project / "README.md").exists()
