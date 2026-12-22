# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import json
import subprocess
import sys
from importlib.metadata import PackageNotFoundError
from typing import TYPE_CHECKING

import pytest

from camas.main.dispatch import dispatch, run_cli
from camas.main.state import EMPTY_STATE
from camas.mcp import extra
from camas.mcp.cli import main

if TYPE_CHECKING:
	from pathlib import Path


def _which(name: str) -> str | None:
	return f"/usr/bin/{name}" if name in {"uv", "uvx"} else None


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("shutil.which", _which)
	monkeypatch.setattr(extra, "running_version", lambda: "0.1.34")
	return tmp_path


def _init(*argv: str) -> int | str | None:
	with pytest.raises(SystemExit) as exited:
		main(["init", *argv])
	return exited.value.code


def _write_header(project: Path, requirement: str) -> None:
	(project / "tasks.py").write_text(
		f'# /// script\n# dependencies = ["{requirement}"]\n# ///\nfrom camas import Task\n',
		encoding="utf-8",
	)


@pytest.mark.parametrize("requirement", ["camas", "camas>=0.0.1", "camas==0.0.1", "camas[check]"])
@pytest.mark.parametrize(
	("argv", "uvx_init"),
	[
		([], "uvx 'camas[mcp]==0.1.34' mcp init --launcher uvx"),
		(["--launcher", "uv"], "uvx 'camas[mcp]==0.1.34' mcp init --launcher uvx"),
		(["--claude"], "uvx 'camas[mcp]==0.1.34' mcp init --claude --launcher uvx"),
	],
)
def test_init_refuses_a_header_without_the_extra(
	project: Path,
	capsys: pytest.CaptureFixture[str],
	requirement: str,
	argv: list[str],
	uvx_init: str,
) -> None:
	_write_header(project, requirement)
	assert _init(*argv) == 2
	assert [path.name for path in project.iterdir()] == ["tasks.py"]
	err = capsys.readouterr().err
	assert "camas mcp init: requires feature camas[mcp]" in err
	assert f"`{uvx_init}`" in err


@pytest.mark.parametrize("requirement", ["camas[mcp]", "camas[check,mcp]>=0.0.1", "camas[all]"])
def test_init_accepts_a_header_with_the_extra(project: Path, requirement: str) -> None:
	_write_header(project, requirement)
	assert _init() == 0


@pytest.mark.parametrize("options", [[], ["--verbose"]])
def test_the_starter_gets_a_launcher_that_starts(
	project: Path, monkeypatch: pytest.MonkeyPatch, options: list[str]
) -> None:
	with pytest.raises(SystemExit, match="0"):
		dispatch(EMPTY_STATE, ["--init", *options])
	monkeypatch.setattr("sys.argv", ["tasks.py", "mcp", "init"])
	with pytest.raises(SystemExit, match="0"):
		run_cli({})
	launcher = json.loads((project / ".mcp.json").read_text(encoding="utf-8"))["mcpServers"][
		"camas"
	]
	assert (launcher["command"], launcher["args"][0]) == ("uv", "run")
	started = subprocess.run(
		[sys.executable, *launcher["args"][1:]],
		stdin=subprocess.DEVNULL,
		capture_output=True,
		text=True,
		check=False,
	)
	assert started.returncode == 0, started.stderr


def test_launcher_uvx_needs_no_extra_in_the_header(project: Path) -> None:
	_write_header(project, "camas")
	assert _init("--launcher", "uvx") == 0
	assert '"command": "uvx"' in (project / ".mcp.json").read_text(encoding="utf-8")


def _locked(*names: str) -> bytes:
	return "".join(f'[[package]]\nname = "{name}"\nversion = "1"\n\n' for name in names).encode()


@pytest.mark.parametrize("argv", [[], ["--claude"], ["--launcher", "uv"]])
def test_init_refuses_a_lock_without_the_extra(
	project: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
	(project / "uv.lock").write_bytes(_locked("camas", "pydantic", "mcp-types"))
	assert _init(*argv) == 2
	assert [path.name for path in project.iterdir()] == ["uv.lock"]
	assert capsys.readouterr().err == (f"{extra.missing_extra_error(claude='--claude' in argv)}\n")


@pytest.mark.parametrize(
	"lock",
	[
		pytest.param(_locked("camas", "mcp"), id="with-the-extra"),
		pytest.param(_locked("pydantic"), id="camas-from-path"),
		pytest.param(b"\xff", id="unreadable"),
	],
)
def test_init_accepts_a_lock_not_known_to_lack_the_extra(project: Path, lock: bytes) -> None:
	(project / "uv.lock").write_bytes(lock)
	assert _init() == 0
	assert '"args": ["run", "camas", "mcp"]' in (project / ".mcp.json").read_text(encoding="utf-8")


def _not_installed(name: str) -> str:
	raise PackageNotFoundError(name)


@pytest.mark.parametrize("argv", [[], ["--claude"]])
def test_init_without_the_extra_installed_gives_the_same_error(
	project: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
	argv: list[str],
) -> None:
	monkeypatch.setattr(extra, "version", _not_installed)
	assert _init(*argv) == 2
	assert not any(project.iterdir())
	assert capsys.readouterr().err == f"{extra.missing_extra_error(claude=bool(argv))}\n"


def test_init_with_a_broken_install_names_the_module(
	project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delitem(sys.modules, "camas.mcp.scaffold", raising=False)
	monkeypatch.setitem(sys.modules, "pydantic", None)
	assert _init() == 2
	assert not any(project.iterdir())
	err = capsys.readouterr().err
	assert "failed to import 'pydantic'" in err
	assert "not a missing camas[mcp] extra" in err
