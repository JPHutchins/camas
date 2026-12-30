# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

import pytest

from camas import Config, Task
from camas.effect.status import Status
from camas.main.parser import build_parser, parse_duration, resolve_jobs
from camas.main.state import LoadOk

if TYPE_CHECKING:
	from collections.abc import Mapping

pytestmark = pytest.mark.fast


def test_parser_has_expression_arg() -> None:
	parser = build_parser()
	args = parser.parse_args(['Task("echo hi")'])
	assert args.expression == 'Task("echo hi")'
	assert args.dry_run is False


def test_parser_dry_run_flag() -> None:
	parser = build_parser()
	args = parser.parse_args(["--dry-run", 'Task("echo hi")'])
	assert args.dry_run is True


def test_parser_verbose_flag() -> None:
	assert build_parser().parse_args(["--init", "--verbose"]).verbose is True
	assert build_parser().parse_args(["--init"]).verbose is False


def test_parser_jobs_flag() -> None:
	assert build_parser().parse_args(["--jobs", "4", "x"]).jobs == 4


def test_parser_jobs_defaults_none() -> None:
	assert build_parser().parse_args(["x"]).jobs is None


@pytest.mark.parametrize("bad", ["0", "-2", "abc"])
def test_parser_jobs_rejects_invalid(bad: str) -> None:
	with pytest.raises(SystemExit):
		build_parser().parse_args(["--jobs", bad, "x"])


def test_resolve_jobs_cli_wins(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "2")
	assert resolve_jobs(8) == 8


def test_resolve_jobs_env_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "3")
	assert resolve_jobs(None) == 3


def test_resolve_jobs_unset(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv("CAMAS_JOBS", raising=False)
	assert resolve_jobs(None) is None


def test_resolve_jobs_bad_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	with pytest.raises(ValueError, match="CAMAS_JOBS expects"):
		resolve_jobs(None)


def test_resolve_jobs_nonpositive_env_raises(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "0")
	with pytest.raises(ValueError, match=">= 1"):
		resolve_jobs(None)


def test_build_parser_format_help_no_tasks_no_effects(monkeypatch: pytest.MonkeyPatch) -> None:
	from typing import Any

	from camas.main import effects as effects_mod

	def empty_discover() -> tuple[Mapping[str, Any], tuple[tuple[str, Any], ...]]:
		return {}, ()

	# patch discover_effects, not available_effects: mypyc compiled-to-compiled calls bypass the module dict
	monkeypatch.setattr(effects_mod, "discover_effects", empty_discover)
	parser = build_parser()
	out = parser.format_help()
	assert "Available tasks" not in out
	assert "Available Effects" not in out
	assert "Try:" in out


def test_help_shows_a_percent_from_the_config(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("COLUMNS", "1000")
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	config = Config(
		default_task=Task("date +%d"), default_effects=(Status(started_fmt="0% {name}"),)
	)
	out = build_parser(LoadOk({}, None, {}, config)).format_help()
	assert "with no argument, runs date +%d\n" in out
	assert "(default: (Status(started_fmt='0% {name}'),);" in out


def test_parse_duration_units() -> None:
	assert parse_duration("1h") == 3600.0
	assert parse_duration("90") == 90.0
	assert parse_duration("0.25s") == 0.25


def test_parse_duration_rejects_garbage() -> None:
	with pytest.raises(argparse.ArgumentTypeError, match="duration"):
		parse_duration("soon")
	with pytest.raises(argparse.ArgumentTypeError, match="duration"):
		parse_duration("5x")


def test_parse_duration_rejects_nonpositive() -> None:
	with pytest.raises(argparse.ArgumentTypeError, match="positive"):
		parse_duration("0")
	with pytest.raises(argparse.ArgumentTypeError, match="positive"):
		parse_duration("0ms")


def test_under_flag_parses_to_seconds() -> None:
	assert build_parser().parse_args(["check", "--under", "500ms"]).under == 0.5
