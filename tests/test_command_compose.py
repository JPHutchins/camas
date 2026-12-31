# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A Command composes Commands (#404): lexical params shared by identity."""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath
from textwrap import dedent
from typing import TYPE_CHECKING, Any

import pytest

if sys.version_info >= (3, 11):
	from typing import assert_type
else:  # pragma: no cover
	from typing_extensions import assert_type

from camas import Command, Parallel, Param, Pipe, Project, Sequential, Task, by_suffix
from camas.core.attached import command_shape, scoped_tasks
from camas.core.traversal import flatten_leaves
from camas.main.command import (
	command_node,
	filled_command,
	format_command_listing,
	placeholder_warnings,
)
from camas.main.compose import load_py_tasks_state, state_from_scope
from camas.main.compose.rebase import rebase_command
from camas.main.dispatch import dispatch
from camas.main.state import LoadOk
from camas.main.tasks import name_scope_commands
from camas.mcp import serve
from camas.mcp.catalog import to_list_response
from camas.mcp.serve import Compat, Session
from camas.v0.command import NEVER_COMPOSES, surfaced_params

if TYPE_CHECKING:
	from collections.abc import Callable

	from mcp import types

	from camas.main.state import TasksState
	from camas.v0.task import TaskNode

PRINT_ARGS = "import sys; print(len(sys.argv) - 1, *sys.argv[1:], sep='|')"

CHIP = Param(str, "nrf52840", help="target chip")
BUILD_FW = Command(Task(("python", "-c", PRINT_ARGS, "build", "{chip}")), params={"chip": CHIP})
FLASH = Command(Task(("python", "-c", PRINT_ARGS, "flash", "{chip}")), params={"chip": CHIP})
SHIP = Command(BUILD_FW, FLASH)


def _loaded(scope: dict[str, object]) -> LoadOk:
	state = state_from_scope(scope)
	assert isinstance(state, LoadOk)
	return state


def _exit_code(state: TasksState, argv: list[str]) -> object:
	with pytest.raises(SystemExit) as exit_info:
		dispatch(state, argv)
	return exit_info.value.code


def test_a_command_runs_inner_commands_in_order_at_any_depth(
	capfd: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"ship": Command(SHIP, Command(Command(Task(("python", "-c", "print(3)")))))})
	assert _exit_code(state, ["ship", "--chip", "nrf5340"]) == 0
	assert capfd.readouterr().out.splitlines() == ["2|build|nrf5340", "2|flash|nrf5340", "3"]


def test_a_cli_expression_holding_a_command_is_still_refused(
	capsys: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"build_fw": BUILD_FW, "flash": FLASH, "ship": SHIP})
	assert _exit_code(state, ["flash | ship"]) == 2
	assert NEVER_COMPOSES in capsys.readouterr().err
	assert _exit_code(state, ["build_fw + flash"]) == 2
	assert NEVER_COMPOSES in capsys.readouterr().err


def test_passthrough_reaches_one_task_through_a_chain_of_one_task_commands(
	capfd: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"t": Command(Command(Task(("python", "-c", PRINT_ARGS))))})
	assert _exit_code(state, ["t", "--", "-x"]) == 0
	assert capfd.readouterr().out.splitlines() == ["1|-x"]
	assert _exit_code(_loaded({"ship": SHIP}), ["ship", "--", "-x"]) != 0


def test_an_inner_command_keeps_its_env_and_cwd_as_a_nested_sequential() -> None:
	inner = Command(Task("probe"), env={"K": "inner", "I": "i"}, cwd="fw")
	leaf = scoped_tasks(Command(inner, env={"K": "outer", "O": "o"}, cwd="app"))
	assert isinstance(leaf, Task)
	assert leaf.env == {"K": "inner", "O": "o", "I": "i"}
	assert leaf.cwd == Path("fw")
	sibling = scoped_tasks(Command(Command("a"), "b", env={"O": "o"}, cwd="app"))
	assert all(
		info.task.env == {"O": "o"} and info.task.cwd == Path("app")
		for info in flatten_leaves(sibling)
	)


def test_an_inner_command_keeps_its_binding_name_in_dry_run_and_list(
	capsys: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"build_fw": BUILD_FW, "flash": FLASH, "ship": SHIP})
	assert _exit_code(state, ["ship", "--dry-run"]) == 0
	tree = capsys.readouterr().out
	assert "build_fw: " in tree
	assert "flash: " in tree
	assert [task.name for task in state.commands["ship"].tasks] == ["build_fw", "flash"]
	assert "  ship      build_fw, flash" in format_command_listing(state.commands, color=False)
	single = _loaded({"flash": FLASH, "ship": Command(FLASH)}).commands
	assert "  ship   flash" in format_command_listing(single, color=False)
	anonymous = _loaded({"ship": Command(Command("probe-rs run"))}).commands
	assert "  ship  probe-rs run" in format_command_listing(anonymous, color=False)


async def test_camas_command_reports_inner_leaves_by_their_binding_name(tmp_path: Path) -> None:
	state = _loaded({"build_fw": BUILD_FW, "flash": FLASH, "ship": SHIP})
	session = Session(state._replace(source=tmp_path / "tasks.py"), tmp_path, Compat(False))
	result: types.CallToolResult = await serve.call(
		session, "camas_command", {"name": "ship", "params": {"chip": "nrf5340"}}
	)
	assert result.isError is False
	text = "\n".join(getattr(content, "text", "") for content in result.content)
	assert "ok     build_fw (" in text
	assert "ok     flash (" in text


def test_flash_runs_the_same_argv_inside_ship_as_alone() -> None:
	inside = _argvs_of(command_node(SHIP, (), {"chip": "x"}))[1]
	assert inside == _argvs_of(command_node(FLASH, (), {"chip": "x"}))[0]
	assert inside == ("python", "-c", PRINT_ARGS, "flash", "x")


def test_an_inner_undeclared_placeholder_stays_literal_though_the_outer_declares_it() -> None:
	x = Param(str)
	outer = Command(Command(Task(("echo", "{x}"))), Task(("echo", "{x}")), params={"x": x})
	assert [info.task.cmd for info in flatten_leaves(command_node(outer, (), {"x": "1"}))] == [
		("echo", "{x}"),
		("echo", "1"),
	]


def test_an_outer_env_reaches_inner_leaves_already_filled() -> None:
	x = Param(str)
	inner = Command(Task(("echo", "{x}"), env={"L": "{x}"}))
	node = command_node(
		Command(inner, env={"K": "{x}"}, cwd="b/{x}", params={"x": x}), (), {"x": "1"}
	)
	assert isinstance(node, Task)
	assert node.env == {"K": "1", "L": "{x}"}
	assert node.cwd == Path("b/1")


def test_a_filled_value_is_never_refilled_by_an_enclosing_scope() -> None:
	elf = Param(str)
	inner = Command(Task(("flash", "--chip", "{chip}")), params={"chip": Param(str)})
	outer = Command(inner, Task(("load", "{elf}")), params={"elf": elf})
	assert _argvs_of(command_node(outer, (), {"chip": "{elf}", "elf": "fw.elf"})) == [
		("flash", "--chip", "{elf}"),
		("load", "fw.elf"),
	]


def _argvs_of(node: TaskNode) -> list[str | tuple[str, ...]]:
	return [info.task.cmd for info in flatten_leaves(node)]


def test_params_surface_transitively_but_params_is_only_what_was_declared() -> None:
	speed = Param(int, 4000)
	outer = Command(Command(SHIP, params={"speed": speed}), "pytest")
	assert dict(outer.params) == {}
	assert dict(surfaced_params(outer)) == {"speed": speed, "chip": CHIP}


def test_equal_but_distinct_params_under_one_name_are_refused() -> None:
	twin = Param(str, "nrf52840", help="target chip")
	assert twin == CHIP
	other = Command("probe {chip}", params={"chip": twin})
	with pytest.raises(ValueError, match="param 'chip' is declared by two different Param objects"):
		Command(FLASH, other)
	with pytest.raises(ValueError, match="declare one Param and pass it to every Command"):
		Command(FLASH, params={"chip": twin})


def test_one_value_and_the_shared_default_reach_every_command(
	capfd: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"ship": SHIP})
	assert _exit_code(state, ["ship"]) == 0
	assert capfd.readouterr().out.splitlines() == ["2|build|nrf52840", "2|flash|nrf52840"]


def test_an_inner_param_is_keyword_only_on_the_outer_cli(
	capfd: pytest.CaptureFixture[str],
) -> None:
	state = _loaded({"ship": SHIP, "listed": Command(BUILD_FW, FLASH, params={"chip": CHIP})})
	assert _exit_code(state, ["ship", "--chip=nrf5340"]) == 0
	assert capfd.readouterr().out.splitlines() == ["2|build|nrf5340", "2|flash|nrf5340"]
	assert _exit_code(state, ["ship", "nrf5340"]) == 2
	assert "ship takes at most 0 positional values, got 1: nrf5340" in capfd.readouterr().err
	assert _exit_code(state, ["listed", "nrf5340"]) == 0
	assert capfd.readouterr().out.splitlines() == ["2|build|nrf5340", "2|flash|nrf5340"]
	assert _exit_code(state, ["ship", "--help"]) == 0
	helped = capfd.readouterr().out
	assert "usage: camas ship [-h] [--dry-run] [--chip VALUE]\n" in helped
	assert "  --chip  str, default 'nrf52840', by flag only  target chip\n" in helped


def test_an_outer_command_takes_an_inner_version_by_the_collision_path(
	capfd: pytest.CaptureFixture[str],
) -> None:
	release = Command(
		Task(("python", "-c", PRINT_ARGS, "{version}")), params={"version": Param(str)}
	)
	state = _loaded({"both": Command(Task(("python", "-c", "print('test')")), release)})
	assert _exit_code(state, ["both", "--version", "1.2"]) == 0
	assert capfd.readouterr().out.splitlines() == ["test", "1|1.2"]


async def test_camas_list_and_camas_command_use_the_surfaced_params(tmp_path: Path) -> None:
	state = _loaded({"ship": SHIP})
	listed = to_list_response({}, commands=state.commands)
	assert [p.name for p in listed.commands[0].params] == ["chip"]
	session = Session(state._replace(source=tmp_path / "tasks.py"), tmp_path, Compat(False))
	result = await serve.call(session, "camas_command", {"name": "ship", "params": {"bogus": "1"}})
	assert result.isError is True


def test_param_identity_survives_loading_and_rebasing(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(
		dedent("""\
			from camas import Command, Param
			chip = Param(str)
			flash = Command("probe-rs run --chip {chip}", params={"chip": chip})
			ship = Command("cargo build --features {chip}", flash, params={"chip": chip})
			""")
	)
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadOk)
	ship = state.commands["ship"]
	inner = ship.tasks[1]
	assert isinstance(inner, Command)
	assert inner.params["chip"] is ship.params["chip"] is state.commands["flash"].params["chip"]
	rebased = rebase_command(ship, PurePosixPath("apps/x"), "x")
	rebased_inner = rebased.tasks[1]
	assert isinstance(rebased_inner, Command)
	assert rebased_inner.params["chip"] is rebased.params["chip"] is ship.params["chip"]
	assert rebased_inner.cwd is None
	assert rebased.cwd == Path("apps/x")


def test_plus_nests_a_command_with_fields_and_extends_a_plain_one() -> None:
	assert Command(BUILD_FW, FLASH) == BUILD_FW + FLASH
	assert Command(BUILD_FW, FLASH, Task("pytest hil")) == SHIP + "pytest hil"
	assert Command(BUILD_FW, FLASH, Task("a"), Task("b")) == SHIP + (Task("a"), Task("b"))  # noqa: RUF005
	assert (SHIP + FLASH).params == {}


def test_extend_and_remove_keep_the_command_scope() -> None:
	scoped = Command("a", env={"K": "v"}, cwd="fw", help="h", name="n", params={"chip": CHIP})
	extended = scoped.extend(FLASH)
	assert extended.tasks == (Task("a"), FLASH)
	assert (extended.name, dict(extended.env), extended.cwd, extended.help) == (
		"n",
		{"K": "v"},
		Path("fw"),
		"h",
	)
	assert extended.params["chip"] is CHIP
	assert extended - FLASH == scoped
	assert Command(FLASH) == SHIP - BUILD_FW
	with pytest.raises(ValueError, match="not a direct task"):
		SHIP.remove("pytest")
	with pytest.raises(ValueError, match="a Command needs at least one task"):
		FLASH.remove(FLASH.tasks)


def test_a_command_on_the_right_of_plus_makes_a_command() -> None:
	assert Command("build", FLASH) == assert_type(Task("build") + FLASH, Command)
	assert Command(Sequential("a", "b"), FLASH) == assert_type(
		Sequential("a", "b") + FLASH, Command
	)
	assert Command(Pipe("gen", "upper"), FLASH) == assert_type(
		Pipe("gen", "upper") + FLASH, Command
	)
	assert Command("build", FLASH) == assert_type("build" + FLASH, Command)


REFUSED: tuple[tuple[Callable[[Any], object], type[Exception], str], ...] = (
	(lambda c: Parallel("a", "b") + c, ValueError, "a Command cannot hold a Parallel"),
	(lambda c: Project("libs") + c, ValueError, "a Command cannot hold a Project"),
	(lambda c: c.extend(("pytest", "hil")), TypeError, "ambiguous with a tuple command"),
	(lambda c: c | Task("a"), TypeError, "unsupported operand"),
	(lambda c: c > Task("a"), TypeError, "not supported"),
)


@pytest.mark.parametrize(("operate", "error", "message"), REFUSED)
def test_a_command_refuses_a_parallel_an_ambiguous_tuple_and_pipe_or_parallel_operators(
	operate: Callable[[Any], object], error: type[Exception], message: str
) -> None:
	with pytest.raises(error, match=message):
		operate(FLASH)


def test_paths_are_rebased_to_the_command_cwd_they_run_in() -> None:
	scoped = Command(Task("ruff check {paths}", paths="fw/src"), cwd="fw")
	assert _argvs_of(command_node(scoped, (), {})) == ["ruff check src"]
	child = Command(Task("ruff check {paths}", paths="."))
	rebased = rebase_command(child, PurePosixPath("apps/x"), "x")
	assert _argvs_of(command_node(rebased, (), {})) == ["ruff check ."]
	nested = Command(Command(Task("ruff check {paths}", paths="fw/src")), cwd="fw")
	assert _argvs_of(command_node(nested, (), {})) == ["ruff check src"]


def test_each_scope_text_is_filled_once_and_only_by_its_own_params() -> None:
	a, b, chip = Param(str), Param(str), Param(str)
	twice = Command(Task(("run",)), cwd="d/{a}", params={"a": a, "b": b})
	assert command_node(twice, (), {"a": "{b}", "b": "Z"}).cwd == Path("d/{b}")
	inner_fills_outer = Command(
		Command(Task(("probe",)), params={"chip": chip}), cwd="boards/{chip}"
	)
	assert command_node(inner_fills_outer, (), {"chip": "nrf"}).cwd == Path("boards/{chip}")


def test_a_loaded_or_rebased_listed_inner_command_is_warned_once() -> None:
	flash = Command("probe-rs run --chip {chip}")
	state = _loaded({"flash": flash, "ship": Command(flash, "pytest")})
	assert placeholder_warnings(state.commands) == (
		"command 'flash' runs {chip} literally: declare it in params= to fill it",
	)
	rebased = {
		f"x.{name}": rebase_command(command, PurePosixPath("apps/x"), "x")
		for name, command in state.commands.items()
	}
	assert placeholder_warnings(rebased) == (
		"command 'x.flash' runs {chip} literally: declare it in params= to fill it",
	)


def test_a_named_inline_copy_that_differs_from_the_listed_command_is_warned_under_its_name() -> (
	None
):
	listed = Command("probe {chip}", params={"chip": CHIP}, name="flash")
	inline = Command(Command("probe {chip}", name="flash"), "pytest")
	assert placeholder_warnings(name_scope_commands({"flash": listed, "ship": inline})) == (
		"command 'flash' runs {chip} literally: declare it in params= to fill it",
	)


def test_an_inner_copy_with_reordered_env_is_warned_once() -> None:
	listed = Command("probe {x}", env={"A": "1", "B": "2"})
	ship = Command(Command("probe {x}", env={"B": "2", "A": "1"}, name="a"), "pytest")
	assert placeholder_warnings(name_scope_commands({"a": listed, "ship": ship})) == (
		"command 'a' runs {x} literally: declare it in params= to fill it",
	)


def test_an_inner_copy_with_only_a_different_cwd_is_warned_once() -> None:
	listed = Command(Task("probe"), name="flash", cwd="fw")
	ship = Command(Command(Task("probe"), name="flash", cwd="boards/{chip}"), "pytest")
	assert placeholder_warnings(name_scope_commands({"flash": listed, "ship": ship})) == (
		"command 'flash' runs {chip} literally: declare it in params= to fill it",
	)


def test_a_rebased_listed_command_with_by_suffix_paths_is_warned_once() -> None:
	flash = Command(Task("probe {chip} {paths}", paths=by_suffix((".c",))))
	state = _loaded({"flash": flash, "ship": Command(flash, "pytest")})
	rebased = {
		f"x.{name}": rebase_command(command, PurePosixPath("apps/x"), "x")
		for name, command in state.commands.items()
	}
	assert placeholder_warnings(rebased) == (
		"command 'x.flash' runs {chip} literally: declare it in params= to fill it",
	)


def test_a_missing_value_leaves_a_declared_placeholder_literal() -> None:
	assert command_node(Command("x {a}", params={"a": Param(str, "d")}), (), {}) == Task("x {a}")


def test_camas_list_previews_a_nested_command_like_a_flat_one() -> None:
	nested = _loaded({"ship": Command(Command("probe-rs run", cwd="fw"))})
	flat = _loaded({"ship": Command("probe-rs run", cwd="fw")})
	assert to_list_response({}, commands=nested.commands) == to_list_response(
		{}, commands=flat.commands
	)
	assert format_command_listing(nested.commands, color=False) == format_command_listing(
		flat.commands, color=False
	)


def test_an_inner_command_reports_under_a_listed_key_only_when_its_name_is_unique() -> None:
	first = Command("probe {x}", name="flash")
	second = Command("probe {y}", name="flash")
	assert placeholder_warnings(
		{"one": first, "two": second, "ship": Command(first, "pytest")}
	) == (
		"command 'one' runs {x} literally: declare it in params= to fill it",
		"command 'ship' runs {x} literally: declare it in the params= of the inner Command that runs it",
		"command 'two' runs {y} literally: declare it in params= to fill it",
	)


def test_an_unlisted_named_inner_command_reports_under_its_runnable_encloser() -> None:
	speed = Param(int, 1)
	helper = Command("probe {chip}", "run", name="helper", params={"speed": speed})
	assert placeholder_warnings({"ship": Command(helper, "pytest")}) == (
		"command 'ship' runs {chip} literally: declare it in the params= of the inner Command that runs it",
		"command 'ship' has an inner Command that declares param 'speed' but never uses {speed}",
	)


def test_a_doubling_command_dag_is_built_loaded_checked_and_rebased_per_distinct_command() -> None:
	command = Command("probe {x}", params={"x": Param(str)})
	for _ in range(25):
		command = Command(command, command)
	assert list(surfaced_params(command)) == ["x"]
	assert placeholder_warnings({"deep": command}) == ()
	loaded = _loaded({"deep": command}).commands["deep"]
	assert placeholder_warnings({"deep": loaded}) == ()
	rebased = rebase_command(loaded, PurePosixPath("apps/x"), "x")
	assert list(surfaced_params(rebased)) == ["x"]
	assert command_shape(loaded).name == "deep"
	assert isinstance(filled_command(loaded, {"x": "1"}).tasks[0], Command)


def test_a_nested_task_of_a_command_with_a_cwd_covers_what_it_covers_in_its_project() -> None:
	command = Command(Task("t {paths}", paths="src"), cwd="fw")
	rebased = rebase_command(command, PurePosixPath("apps/x"), "x")
	assert [
		info.task.cmd
		for one in (command, rebased)
		for info in flatten_leaves(scoped_tasks(filled_command(one, {})))
	] == ["t src", "t src"]


def test_an_inner_command_takes_its_paths_from_the_cwd_of_each_command_around_it() -> None:
	lint = Command(Task("t {paths}", paths="src"))
	commands = (
		Command(lint, cwd="rust"),
		Command(Command(lint), cwd="rust"),
		Command(lint),
		Command(Command(lint, cwd="rust"), lint, Command(lint, cwd="py")),
	)
	for command in commands:
		rebased = rebase_command(command, PurePosixPath("api"), "api")
		assert _argvs_of(command_node(rebased, (), {})) == _argvs_of(command_node(command, (), {}))
