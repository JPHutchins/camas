# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""`python -m docs.readme --watch`: re-render README.md whenever its inputs change."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from docs.readme import BANNER, main
from docs.readme.template import referenced

if TYPE_CHECKING:
	from collections.abc import Callable

	import pytest


def test_watch_rerenders_on_each_change_and_stops_on_ctrl_c(
	project: Path,
	template: Callable[[str], None],
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	template("first\n")
	naps = iter(range(3))

	def nap(_: float) -> None:
		match next(naps):
			case 0:
				template("second\n")
				later = (project / "docs" / "README.in.md").stat().st_mtime_ns + 10**9
				os.utime(project / "docs" / "README.in.md", ns=(later, later))
			case 1:
				pass
			case _:
				raise KeyboardInterrupt

	monkeypatch.setattr("docs.readme.time.sleep", nap)
	assert main(["--watch"]) == 0
	out, err = capsys.readouterr()
	assert (project / "README.md").read_text(encoding="utf-8") == f"{BANNER}\nsecond\n"
	assert out.count("regenerated") == 2
	assert (
		err == "watching docs/README.in.md, src/, and the files its directives read; Ctrl-C stops\n"
	)


def test_watch_rerenders_when_a_file_its_directives_read_changes(
	project: Path,
	template: Callable[[str], None],
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	shown = project / "shown.toml"
	shown.write_text("a = 1\n", encoding="utf-8")
	template("<!-- GENERATED: file shown.toml -->\n")
	naps = iter(range(2))

	def nap(_: float) -> None:
		match next(naps):
			case 0:
				shown.write_text("a = 2\n", encoding="utf-8")
				later = shown.stat().st_mtime_ns + 10**9
				os.utime(shown, ns=(later, later))
			case _:
				raise KeyboardInterrupt

	monkeypatch.setattr("docs.readme.time.sleep", nap)
	assert main(["--watch"]) == 0
	assert "a = 2" in (project / "README.md").read_text(encoding="utf-8")
	assert capsys.readouterr().out.count("regenerated") == 2


def test_a_cli_directive_s_tasks_py_is_an_input() -> None:
	assert referenced(
		"<!-- GENERATED: cli tests/fixtures/app --list -->\n<!-- GENERATED: cli - --help -->\ntext"
	) == (Path("tests/fixtures/app/tasks.py"),)
