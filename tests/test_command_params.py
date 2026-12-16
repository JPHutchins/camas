# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Command params (#396): typed values the CLI and MCP fill, substituted per argv token."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from textwrap import dedent
from typing import TYPE_CHECKING, Any

import pytest

from camas import Command, Param, Sequential, Task
from camas.core.traversal import flatten_leaves
from camas.main.command import command_node, placeholder_warnings
from camas.main.compose import load_py_tasks_state, state_from_scope
from camas.main.dispatch import dispatch
from camas.main.parser import NODE_VERSION, RESERVED_FLAGS
from camas.main.state import LoadErr, LoadOk

if TYPE_CHECKING:
	from collections.abc import Mapping

	from camas.main.state import TasksState
	from camas.v0.effect import Effect
	from camas.v0.task import TaskNode

PRINT_ARGS = "import sys; print(len(sys.argv) - 1, *sys.argv[1:], sep='|')"


def _state(commands: Mapping[str, Command], tasks: Mapping[str, TaskNode] | None = None) -> LoadOk:
	effects: dict[str, type[Effect[Any]]] = {}
	return LoadOk(
		tasks=dict(tasks or {}), source=None, scope_effects=effects, commands=dict(commands)
	)


def _exit_code(state: TasksState, argv: list[str]) -> object:
	with pytest.raises(SystemExit) as exit_info:
		dispatch(state, argv)
	return exit_info.value.code


RELEASE = Command(
	Task(("python", "-c", PRINT_ARGS, "{version}")),
	params={"version": Param(str, help="the release version")},
	help="stand-in for this repo's release",
)
FLASH = Command(
	f'python -c "{PRINT_ARGS}" --chip {{chip}} --speed {{speed}}',
	params={"chip": Param(str, "nrf52840"), "speed": Param(int, 4000)},
)
STATE = _state({"release": RELEASE, "flash": FLASH})


def test_steps_become_a_sequential_and_one_step_is_unchanged() -> None:
	assert Command("a", "b").body == Sequential("a", "b")
	assert Command("a").body == Task("a")
	assert Command(("a", "b")).body == Task(("a", "b"))
	with pytest.raises(TypeError):
		Command()  # type: ignore[call-arg]  # ty: ignore[missing-argument]


def test_param_types_and_defaults_are_checked() -> None:
	with pytest.raises(TypeError, match=r"a Param\(int\) default must be an int, got 'x'"):
		Param(int, "x")  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]
	with pytest.raises(TypeError, match=r"a Param\(str\) default must be a str, got 1"):
		Param(str, 1)  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]
	with pytest.raises(TypeError, match="a Param type is str, int or float, not list"):
		Param(list)  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]
	with pytest.raises(TypeError, match="not bool"):
		Param(bool, True)
	with pytest.raises(TypeError, match=r"must be an int, got True"):
		Param(int, True)
	union: Any = int | None
	with pytest.raises(
		TypeError, match=r"a Param type is str, int or float, not (Union|int \| None)$"
	):
		Param(union)  # ty: ignore[no-matching-overload]
	assert Param(float, 2).default == 2.0
	assert hash(Param(str, "a")) == hash(Param(str, "a"))


def test_param_order_is_part_of_command_equality() -> None:
	chip, speed = Param(str, "nrf52840"), Param(int, 4000)
	in_order = Command("f {chip} {speed}", params={"chip": chip, "speed": speed})
	assert in_order != Command("f {chip} {speed}", params={"speed": speed, "chip": chip})
	assert in_order == Command("f {chip} {speed}", params={"chip": chip, "speed": speed})
	assert hash(in_order) == hash(
		Command("f {chip} {speed}", params={"chip": chip, "speed": speed})
	)


def test_param_names_and_order_are_checked() -> None:
	with pytest.raises(ValueError, match="required param 'chip' follows an optional one"):
		Command("x", params={"speed": Param(int, 1), "chip": Param(str)})
	for bad in ("my-chip", "1chip", "chip name", "_x", "a\u0301"):
		with pytest.raises(ValueError) as raised:
			Command("x", params={bad: Param(str)})
		assert (
			str(raised.value) == f"a param name is a letter then letters, digits or _, not {bad!r}"
		)
	for good in ("chip", "CHIP", "DRY_RUN", "時間", "x2"):
		assert tuple(Command("x {" + good + "}", params={good: Param(str)}).params) == (good,)


def test_a_unicode_param_fills_by_position_and_by_flag(capfd: pytest.CaptureFixture[str]) -> None:
	jikan = Command(Task(("python", "-c", PRINT_ARGS, "{時間}")), params={"時間": Param(str)})
	for argv in (["jikan", "5s"], ["jikan", "--時間", "5s"], ["jikan", "--時間=5s"]):
		assert _exit_code(_state({"jikan": jikan}), argv) == 0
		assert capfd.readouterr().out.splitlines() == ["1|5s"]


@pytest.mark.parametrize("flag", sorted(RESERVED_FLAGS - {NODE_VERSION}))
def test_a_param_named_after_a_camas_flag_is_a_load_error(flag: str) -> None:
	name = flag.replace("-", "_")
	state = state_from_scope({"flash": Command("x {" + name + "}", params={name: Param(str)})})
	assert isinstance(state, LoadErr)
	assert f"command 'flash' param {name!r} clashes with camas's --{flag} flag" in str(
		state.exception
	)


def test_a_param_named_version_loads() -> None:
	assert isinstance(state_from_scope({"release": RELEASE}), LoadOk)


@pytest.mark.parametrize(
	"argv",
	[
		["release", "0.1.31"],
		["release", "--version=0.1.31"],
		["release", "--version", "0.1.31"],
		["--verbose", "release", "0.1.31"],
	],
)
def test_release_fills_its_version_by_position_or_by_flag(
	argv: list[str], capfd: pytest.CaptureFixture[str]
) -> None:
	assert _exit_code(STATE, argv) == 0
	assert capfd.readouterr().out.splitlines() == ["1|0.1.31"]


@pytest.mark.parametrize(
	("argv", "expected"),
	[
		(["flash"], "4|--chip|nrf52840|--speed|4000"),
		(["flash", "--chip=nrf5340"], "4|--chip|nrf5340|--speed|4000"),
		(["flash", "--chip", "nrf5340", "--speed", "-5"], "4|--chip|nrf5340|--speed|-5"),
		(["flash", "nrf5340", "1000"], "4|--chip|nrf5340|--speed|1000"),
		(["flash", "a b"], "4|--chip|a b|--speed|4000"),
		(["flash", "it's"], "4|--chip|it's|--speed|4000"),
		(["flash", '"{speed}'], '4|--chip|"{speed}|--speed|4000'),
		(["release", "--version=a,b"], "1|a,b"),
	],
)
def test_a_value_fills_exactly_one_argv_token(
	argv: list[str], expected: str, capfd: pytest.CaptureFixture[str]
) -> None:
	assert _exit_code(STATE, argv) == 0
	assert capfd.readouterr().out.splitlines() == [expected]


@pytest.mark.parametrize(
	("argv", "message"),
	[
		(
			["release", "1", "--version=2"],
			"error: release got --version both by position and by name",
		),
		(["release", "1", "2"], "error: release takes at most 1 positional value, got 2: 1 2"),
		(["release"], "error: release requires --version VALUE"),
		(["release", "--dry-run"], "error: release requires --version VALUE"),
		(["flash", "--speed=abc"], "error: --speed expects an int, got 'abc'"),
		(["flash", "--matrix", "chip=a"], "error: --matrix does not apply to a Command"),
		(["flash", "--bogus"], "unrecognized arguments: --bogus"),
		(["flash", "--version=1"], "unrecognized arguments: --version=1"),
	],
)
def test_cli_refusals_exit_2(
	argv: list[str], message: str, capsys: pytest.CaptureFixture[str]
) -> None:
	assert _exit_code(STATE, argv) == 2
	assert message in capsys.readouterr().err


@pytest.mark.parametrize("preview", ["--list", "--tree", "--check", "--effects"])
def test_an_unknown_flag_is_refused_before_a_preview_exits(
	preview: str, capsys: pytest.CaptureFixture[str]
) -> None:
	assert _exit_code(STATE, ["flash", "--bogus", preview]) == 2
	assert "unrecognized arguments: --bogus" in capsys.readouterr().err


@pytest.mark.parametrize(
	("argv", "expected"),
	[
		(["release", "-"], "1|-"),
		(["ratio", "-1e5"], "1|-100000.0"),
		(["ratio", "-inf"], "1|-inf"),
	],
)
def test_a_dash_led_number_or_a_lone_dash_is_a_positional_value(
	argv: list[str], expected: str, capfd: pytest.CaptureFixture[str]
) -> None:
	ratio = Command(Task(("python", "-c", PRINT_ARGS, "{ratio}")), params={"ratio": Param(float)})
	assert _exit_code(_state({"release": RELEASE, "ratio": ratio}), argv) == 0
	assert capfd.readouterr().out.splitlines() == [expected]


@pytest.mark.parametrize("flag", ["-x", "--bogus"])
def test_a_dash_led_non_number_is_still_an_unknown_flag(
	flag: str, capsys: pytest.CaptureFixture[str]
) -> None:
	assert _exit_code(STATE, ["release", flag]) == 2
	assert f"unrecognized arguments: {flag}" in capsys.readouterr().err


def test_a_param_sharing_a_default_axis_name_wins_over_the_axis(
	capfd: pytest.CaptureFixture[str],
) -> None:
	from camas import Config, Parallel

	state = STATE._replace(
		config=Config(default_task=Parallel(Task("t {chip}"), matrix={"chip": ("x",)}))
	)
	assert _exit_code(state, ["flash", "--chip=y"]) == 0
	assert capfd.readouterr().out.splitlines() == ["4|--chip|y|--speed|4000"]


def test_camas_version_is_read_by_position(capsys: pytest.CaptureFixture[str]) -> None:
	camas_version = f"camas {importlib.metadata.version('camas')}"
	lint = _state({"release": RELEASE}, {"lint": Task("ruff check .")})
	for argv in (
		["--version"],
		["--version", "release"],
		["--version", "lint"],
		["--jobs", "2", "--version"],
		["--version", "release", "--version=1"],
		["--version", "release", "--version", "1"],
	):
		assert _exit_code(lint, argv) == 0
		assert capsys.readouterr().out.strip() == camas_version
	for argv in (["lint", "--version"], ["lint + lint", "--version"]):
		assert _exit_code(lint, argv) == 2
		assert "unrecognized arguments: --version" in capsys.readouterr().err


def test_a_task_version_axis_is_filled_after_its_name(capsys: pytest.CaptureFixture[str]) -> None:
	state = _state({}, {"tag": Sequential(Task("git tag {version}"), matrix={"version": ()})})
	assert _exit_code(state, ["tag", "--version=1.2.3", "--dry-run"]) == 0
	assert "git tag 1.2.3" in capsys.readouterr().out
	assert _exit_code(state, ["tag"]) == 2
	assert "provide it with --version VALUE" in capsys.readouterr().err


def test_help_lists_params_and_dry_run_prints_the_substituted_tree(
	capsys: pytest.CaptureFixture[str],
) -> None:
	assert _exit_code(STATE, ["release", "--help"]) == 0
	helped = capsys.readouterr().out
	assert helped.startswith("usage: camas release [-h] [--dry-run] version [-- ARG ...]\n")
	assert "  --version  str, required  the release version\n" in helped
	assert _exit_code(STATE, ["flash", "-h"]) == 0
	assert "  --speed  int, default 4000\n" in capsys.readouterr().out
	assert _exit_code(STATE, ["flash", "--dry-run", "--chip=nrf5340"]) == 0
	assert "--chip nrf5340 --speed 4000" in capsys.readouterr().out


def test_a_value_never_reaches_a_leaf_env_or_name() -> None:
	command = Command(
		Task(("flash", "{chip}"), env={"CHIP": "{chip}"}, cwd="boards/{chip}"),
		params={"chip": Param(str)},
	)
	(leaf,) = (info.task for info in flatten_leaves(command_node(command, (), {"chip": "x"})))
	assert (leaf.cmd, dict(leaf.env), leaf.cwd, leaf.name) == (
		("flash", "x"),
		{"CHIP": "x"},
		Path("boards/x"),
		None,
	)


def test_check_warns_about_undeclared_and_unused_params() -> None:
	command = Command(
		"probe-rs --chip {chip} {CHIP}", params={"chip": Param(str), "speed": Param(int, 1)}
	)
	assert placeholder_warnings({"flash": command}) == (
		"command 'flash' runs {CHIP} literally: declare it in params= to fill it",
		"command 'flash' declares param 'speed' but its body never uses {speed}",
	)


def test_a_mounted_command_keeps_its_params(tmp_path: Path) -> None:
	(tmp_path / "fw").mkdir()
	(tmp_path / "fw" / "tasks.py").write_text(
		dedent("""\
			from camas import Command, Param
			flash = Command("probe-rs --chip {chip}", params={"chip": Param(str, "a")})
		""")
	)
	(tmp_path / "tasks.py").write_text('from camas import Project\nfw = Project("fw")\n')
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadOk)
	assert dict(state.commands["fw.flash"].params) == {"chip": Param(str, "a")}


def test_a_short_param_name_is_never_read_as_an_abbreviated_camas_flag(
	capfd: pytest.CaptureFixture[str],
) -> None:
	state = _state(
		{
			"x": Command(Task(("python", "-c", PRINT_ARGS, "{h}")), params={"h": Param(str, "1")}),
			"release": RELEASE,
		}
	)
	assert _exit_code(state, ["x", "--h", "5"]) == 0
	assert capfd.readouterr().out.splitlines() == ["1|5"]
	assert _exit_code(state, ["release", "--vers", "1"]) == 2
	assert "unrecognized arguments: --vers" in capfd.readouterr().err


def test_a_percent_sign_in_param_help_is_plain_text(capfd: pytest.CaptureFixture[str]) -> None:
	pwm = Command(
		Task(("python", "-c", PRINT_ARGS, "{duty}")),
		params={"duty": Param(int, 50, help="duty cycle in % of period")},
	)
	assert _exit_code(_state({"pwm": pwm}), ["pwm", "--duty=20"]) == 0
	assert capfd.readouterr().out.splitlines() == ["1|20"]


def test_a_param_and_a_default_axis_spelled_apart_do_not_collide(
	capfd: pytest.CaptureFixture[str],
) -> None:
	from camas import Config, Parallel

	command = Command(
		Task(("python", "-c", PRINT_ARGS, "{dry_chip}")), params={"dry_chip": Param(str, "a")}
	)
	state = _state({"c": command})._replace(
		config=Config(default_task=Parallel(Task("t {dry-chip}"), matrix={"dry-chip": ("x",)}))
	)
	assert _exit_code(state, ["c", "--dry-chip=b"]) == 0
	assert capfd.readouterr().out.splitlines() == ["1|b"]


def test_an_unnamed_default_version_axis_hints_the_matrix_flag(
	capsys: pytest.CaptureFixture[str],
) -> None:
	from camas import Config

	state = _state({})._replace(
		config=Config(default_task=Sequential(Task("echo {version}"), matrix={"version": ()}))
	)
	assert _exit_code(state, []) == 2
	assert "provide it with --matrix version=VALUE" in capsys.readouterr().err


def test_a_load_error_is_reported_before_params_are_parsed(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "tasks.py").write_text(
		'from camas import Command, Param\nflash = Command("f {paths}", params={"paths": Param(str)})\n'
	)
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadErr)
	assert _exit_code(state, ["flash", "--paths", "x", "0.1.31"]) != 0
	assert "param 'paths' clashes with camas's --paths flag" in capsys.readouterr().err
