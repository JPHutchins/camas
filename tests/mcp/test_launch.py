# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""How the ``.mcp.json`` entry of one checkout starts a server for the same project in another."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from camas.mcp.forward import Launch, server_parameters
from camas.mcp.launch import Unstartable, project_launch

from ..repositories import add_worktree
from .checkouts import write_entry, write_program


@pytest.fixture(autouse=True)
def no_ambient_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
	for name in ("CAMAS_PROJECT_DIR", "CLAUDE_PROJECT_DIR", "VIRTUAL_ENV"):
		monkeypatch.delenv(name, raising=False)
	write_program(tmp_path / "installed", "tool")
	monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path / "installed"), os.environ["PATH"])))


@pytest.fixture
def linked(repository: Path, tmp_path: Path) -> Path:
	return add_worktree(repository, tmp_path / "linked")


def launched(base: Path, project: Path) -> Launch:
	launch = project_launch(base, project)
	assert isinstance(launch, Launch), launch
	return launch


def test_the_entry_is_expanded_for_the_worktree(
	repository: Path, linked: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("CAMAS_TEST_TOOL", "tool")
	write_entry(
		repository,
		{
			"command": "${CAMAS_TEST_TOOL}",
			"args": ["--directory", "${CLAUDE_PROJECT_DIR:-.}", "mcp", "--plain"],
			"env": {"LEVEL": "${CAMAS_TEST_UNSET:-high}"},
		},
	)
	launch = launched(repository, linked)
	assert Path(launch.command).with_suffix("") == tmp_path / "installed" / "tool"
	assert launch.args == ("--directory", str(linked), "mcp")
	assert launch.env["LEVEL"] == "high"
	assert (launch.cwd, launch.project) == (linked, linked)


@pytest.mark.parametrize(
	("args", "expected", "claude_project"),
	[
		(["mcp"], ("mcp",), "project"),
		(["mcp", "--root", "project"], ("mcp", "--root", "{}"), "."),
		(["mcp", "--root=project", "--rich"], ("mcp", "--root={}", "--rich"), "."),
	],
)
def test_the_entry_above_the_project_serves_the_project_from_its_own_directory(
	repository: Path,
	linked: Path,
	args: list[str],
	expected: tuple[str, ...],
	claude_project: str,
) -> None:
	"""A camas that doesn't know ``--root`` knows only ``CLAUDE_PROJECT_DIR``."""
	write_entry(repository, {"command": "tool", "args": args, "env": {"CAMAS_PROJECT_DIR": "x"}})
	launch = launched(repository / "project", linked / "project")
	assert launch.args == tuple(arg.format(linked / "project") for arg in expected)
	assert (launch.cwd, launch.project) == (linked, linked / "project")
	env = server_parameters(launch).env
	assert env is not None
	assert (env["CLAUDE_PROJECT_DIR"], env["CAMAS_PROJECT_DIR"]) == (
		str(linked / claude_project),
		str(linked / "project"),
	)


def test_the_nearest_entry_is_the_one_used(repository: Path, linked: Path) -> None:
	write_entry(repository, {"command": "tool", "args": ["outer"]})
	write_entry(repository / "project", {"command": "tool", "args": ["inner"]})
	launch = launched(repository / "project", linked / "project")
	assert (launch.args, launch.cwd) == (("inner",), linked / "project")


def test_an_entry_above_the_checkout_is_not_searched(
	repository: Path, linked: Path, tmp_path: Path
) -> None:
	write_entry(tmp_path, {"command": "tool"})
	refused = project_launch(repository / "project", linked / "project")
	assert isinstance(refused, Unstartable)
	assert str(repository) in refused.reason


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
def test_every_path_into_this_checkout_becomes_the_same_path_in_the_other(
	repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool, reverse: bool
) -> None:
	linked = add_worktree(repository, (repository if nested else tmp_path) / "trees" / "one")
	ours, theirs = (linked, repository) if reverse else (repository, linked)
	theirs_program = write_program(theirs / ".venv" / "bin", "tool")
	write_program(ours / ".venv" / "bin", "tool")
	outside = str(tmp_path / "installed")
	beside = str(ours / ".." / "tools")
	entries = (str(ours / ".venv" / "bin"), outside, str(theirs / "tools"), beside, "relative")
	monkeypatch.setenv("PATH", os.pathsep.join(entries))
	monkeypatch.setenv("VIRTUAL_ENV", str(ours / ".venv"))
	for command in ("tool", str(ours / ".venv" / "bin" / "tool")):
		write_entry(ours, {"command": command})
		launch = launched(ours, theirs)
		assert Path(launch.command) == theirs_program
		assert launch.env["PATH"].split(os.pathsep) == [
			str(theirs / ".venv" / "bin"),
			outside,
			str(theirs / "tools"),
			beside,
			"relative",
		]
		assert launch.env["VIRTUAL_ENV"] == str(theirs / ".venv")


def test_every_variable_and_argument_into_this_checkout_moves_to_the_other(
	repository: Path, linked: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	outside = str(tmp_path / "installed")
	monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repository / "src"), outside)))
	monkeypatch.setenv("CAMAS_TEST_ROOT", str(repository))
	write_entry(
		repository,
		{
			"command": "tool",
			"args": [
				str(repository / "serve.py"),
				f"--project={repository / 'project'}",
				str(repository / "a=b"),
			],
			"env": {
				"CARGO_TARGET_DIR": str(repository / "target"),
				"CAMAS_TEST_SOURCE": "${CAMAS_TEST_ROOT}/src",
			},
		},
	)
	launch = launched(repository, linked)
	assert launch.args == (
		str(linked / "serve.py"),
		f"--project={linked / 'project'}",
		str(linked / "a=b"),
	)
	env = server_parameters(launch).env
	assert env is not None
	expected = {
		"PYTHONPATH": os.pathsep.join((str(linked / "src"), outside)),
		"CAMAS_TEST_ROOT": str(linked),
		"CARGO_TARGET_DIR": str(linked / "target"),
		"CAMAS_TEST_SOURCE": f"{linked}/src",
	}
	assert {name: env[name] for name in expected} == expected


def test_a_value_that_is_no_path_into_this_checkout_stays(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	url = f"file://{repository.as_posix()}/index"
	variables = {
		"CAMAS_TEST_URL": url,
		"CAMAS_TEST_RELATIVE": str(Path("src", "camas")),
		"CAMAS_TEST_BESIDE": f"{repository}-tools",
		"CAMAS_TEST_EMPTY": "",
	}
	for name, value in variables.items():
		monkeypatch.setenv(name, value)
	args = ("--directory=project", url, f"--index={url}")
	monkeypatch.setenv("CAMAS_TEST_ROOT", str(repository))
	declared = {"CAMAS_TEST_SIBLING": "${CAMAS_TEST_ROOT}-tools"}
	write_entry(repository, {"command": "tool", "args": args, "env": declared})
	launch = launched(repository, linked)
	assert launch.args == args
	env = server_parameters(launch).env
	assert env is not None
	assert {name: env[name] for name in variables} == variables
	assert env["CAMAS_TEST_SIBLING"] == f"{repository}-tools"


def test_a_value_with_several_paths_moves_whole_or_not_at_all(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	assert_moves(
		{
			"{0}/src,{0}/stubs": repository,
			"{0}/src --to {0}": repository,
			"corp=file://{0}/index": repository,
			"jdbc:sqlite://{0}/x.db": repository,
			"{0}/serve --index http://host:80/simple": repository,
			os.pathsep.join(("{0}/bin", "//usr/bin")): linked,
			os.pathsep.join(("{0}/bin", "{0}/tools")): linked,
		},
		repository,
		linked,
		monkeypatch,
	)


def test_the_text_after_a_moved_path_stays(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	assert_moves(
		dict.fromkeys(
			(
				"{0}/build/",
				"{0}/bin/bazel test //...",
				"{0}/run a/../b ./x",
				f"{{0}}{os.sep}tool.cmd /quiet",
				"{0}/src/" + Path(*repository.parts[1:]).as_posix(),
			),
			linked,
		),
		repository,
		linked,
		monkeypatch,
	)


def test_a_value_that_leaves_this_checkout_again_stays(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	up = "../" * (len(repository.parts) + 1)
	back = Path(*repository.parts[1:]).as_posix()
	assert_moves(
		{
			f"{{0}}/run {up}{back}/data": repository,
			f"{{0}}/../{repository.name}/src": repository,
		},
		repository,
		linked,
		monkeypatch,
	)


def assert_moves(
	top_by_value: dict[str, Path], ours: Path, theirs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	for number, value in enumerate(top_by_value):
		monkeypatch.setenv(f"CAMAS_TEST_{number}", value.format(ours))
	write_entry(ours, {"command": "tool"})
	env = launched(ours, theirs).env
	assert [env[f"CAMAS_TEST_{number}"] for number in range(len(top_by_value))] == [
		value.format(top) for value, top in top_by_value.items()
	]


@pytest.mark.parametrize("name", ["HOME", "USERPROFILE", "XDG_CONFIG_HOME"])
def test_the_users_directories_stay_when_the_checkout_is_the_home_directory(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
	monkeypatch.setenv(name, str(repository))
	write_entry(repository, {"command": "tool"})
	assert launched(repository, linked).env[name] == str(repository)


def test_the_entrys_own_path_is_mapped_too(repository: Path, linked: Path) -> None:
	write_program(linked / "bin", "camas")
	write_entry(repository, {"command": "camas", "env": {"PATH": str(repository / "bin")}})
	launch = launched(repository, linked)
	assert Path(launch.command).with_suffix("") == linked / "bin" / "camas"
	assert "VIRTUAL_ENV" not in launch.env


@pytest.mark.skipif(os.name == "nt", reason="a symlink needs a privilege on Windows")
def test_an_environment_linked_into_the_checkout_lies_in_the_checkout(
	repository: Path, linked: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_program(tmp_path / "shared" / "bin", "only-in-main")
	(repository / ".venv").symlink_to(tmp_path / "shared")
	(tmp_path / "alias").symlink_to(repository)
	monkeypatch.setenv("PATH", str(tmp_path / "alias" / ".venv" / "bin"))
	write_entry(repository, {"command": "only-in-main"})
	refused = project_launch(repository, linked)
	assert isinstance(refused, Unstartable)
	assert f"{linked} lacks 'only-in-main'" in refused.reason


def test_a_command_beside_the_entry_starts_in_the_other_checkout(
	repository: Path, linked: Path
) -> None:
	program = write_program(linked / "scripts", "serve")
	write_entry(repository, {"command": "./scripts/serve"})
	assert Path(launched(repository, linked).command) == program
	program.unlink()
	assert isinstance(project_launch(repository, linked), Unstartable)


def test_a_relative_path_entry_starts_in_the_other_checkout(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	program = write_program(repository / "bin", "camas")
	monkeypatch.chdir(repository)
	monkeypatch.setenv("PATH", "bin")
	write_entry(repository, {"command": "camas"})
	assert isinstance(project_launch(repository, linked), Unstartable)
	write_program(linked / "bin", "camas")
	assert Path(launched(repository, linked).command) == linked / "bin" / program.name


@pytest.mark.parametrize("environment", ["{}/.venv", ""])
def test_an_active_environment_the_other_checkout_lacks_is_not_passed_on(
	repository: Path, linked: Path, monkeypatch: pytest.MonkeyPatch, environment: str
) -> None:
	monkeypatch.setenv("VIRTUAL_ENV", environment.format(repository))
	write_entry(repository, {"command": "tool"})
	env = server_parameters(launched(repository, linked)).env
	assert env is not None
	assert "VIRTUAL_ENV" not in env
	assert "PATH" in env


def test_a_checkout_without_the_project_serves_nothing(repository: Path, linked: Path) -> None:
	"""The project above the missing one would answer for it."""
	write_entry(repository, {"command": "tool"})
	(linked / "project" / "tasks.py").unlink()
	(linked / "project").rmdir()
	assert isinstance(project_launch(repository / "project", linked / "project"), Unstartable)
