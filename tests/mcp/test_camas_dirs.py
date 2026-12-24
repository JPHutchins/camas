# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from camas.core.checkout import main_worktree
from camas.core.timings import CacheKey, Observation, load, record_observed
from camas.mcp.camas_dirs import create_camas_dirs
from camas.mcp.cli import main

from ..repositories import add_worktree, create_repository, git

if TYPE_CHECKING:
	from collections.abc import Callable
	from pathlib import Path

STAYS = "recorded times stay in this worktree"


def _camas_dirs(folder: Path) -> set[Path]:
	return set(folder.rglob(".camas"))


def _only_camas(name: str) -> str | None:
	return "/usr/bin/camas" if name == "camas" else None


@pytest.mark.parametrize("project", [".", "project"])
def test_init_in_a_linked_worktree_creates_the_folder_of_the_main_checkout(
	repository: Path, tmp_path: Path, project: str
) -> None:
	own, main = (
		checkout / project / ".camas"
		for checkout in (add_worktree(repository, tmp_path / "linked"), repository)
	)
	said = create_camas_dirs(own.parent).splitlines()
	assert [folder for folder in (own, main) for line in said if f"created {folder} " in line] == [
		own,
		main,
	]
	assert _camas_dirs(tmp_path) == {own, main}
	assert (main / ".gitignore").read_text(encoding="utf-8") == "*\n"
	record_observed(own, [Observation(CacheKey("t", 0), 1.0, succeeded=True)])
	assert (main / "timings.txt").is_file()
	assert not (own / "timings.txt").exists()
	assert load(main)


def test_the_init_command_in_a_linked_worktree_creates_both_folders(
	repository: Path,
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	monkeypatch.chdir(linked)
	monkeypatch.setattr("shutil.which", _only_camas)
	with pytest.raises(SystemExit) as exc:
		main(["init"])
	assert exc.value.code == 0
	said = capsys.readouterr().out
	assert _camas_dirs(tmp_path) == {linked / ".camas", repository / ".camas"}
	assert all(f"created {folder} " in said for folder in _camas_dirs(tmp_path))


def test_init_says_nothing_about_folders_that_exist(repository: Path, tmp_path: Path) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	assert create_camas_dirs(repository)
	assert create_camas_dirs(linked).count("\n") == 1
	assert create_camas_dirs(linked) == ""


def test_init_warns_about_a_project_that_the_main_checkout_lacks(
	repository: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	project = add_worktree(repository, tmp_path / "linked") / "new/app"
	project.mkdir(parents=True)
	said = create_camas_dirs(project)
	assert f"created {project / '.camas'}" in said
	assert said.count("\n") == 1
	assert (
		f"warning: cannot create {repository / 'new' / 'app' / '.camas'}" in capsys.readouterr().err
	)
	assert not (repository / "new").exists()


def _bare(repository: Path, tmp_path: Path) -> Path:
	git(repository, "clone", "--bare", str(repository), str(tmp_path / "bare.git"))
	return tmp_path / "bare.git"


def _submodule(repository: Path, tmp_path: Path) -> Path:
	outer = create_repository(tmp_path / "outer")
	git(
		outer, "-c", "protocol.file.allow=always", "submodule", "add", str(repository), "src/module"
	)
	return outer / "src/module"


def _separate_git_folder(repository: Path, tmp_path: Path) -> Path:
	git(repository, "init", f"--separate-git-dir={tmp_path / 'git-folder'}")
	return repository


@pytest.mark.parametrize("main", [_bare, _submodule, _separate_git_folder])
def test_init_creates_nothing_in_a_git_folder(
	repository: Path, tmp_path: Path, main: Callable[[Path, Path], Path]
) -> None:
	linked = add_worktree(main(repository, tmp_path), tmp_path / "linked")
	assert main_worktree(linked) is None
	said = create_camas_dirs(linked)
	assert f"created {linked / '.camas'}" in said
	assert STAYS in said
	assert _camas_dirs(tmp_path) == {linked / ".camas"}
	assert create_camas_dirs(linked) == ""


def test_init_outside_a_linked_worktree_creates_one_folder(
	repository: Path, tmp_path: Path
) -> None:
	for project in (_submodule(repository, tmp_path), tmp_path, repository):
		said = create_camas_dirs(project)
		assert f"created {project / '.camas'}" in said
		assert said.count("\n") == 1
