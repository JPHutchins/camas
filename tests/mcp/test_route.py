# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Each tool call acts on its caller's checkout, through real servers in real git worktrees."""

from __future__ import annotations

import asyncio
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from mcp import types

from camas.mcp import route, serve
from camas.mcp.route import Callers

from ..repositories import add_worktree, git
from .checkouts import create_project, serving, text, write_entry, write_program

if TYPE_CHECKING:
	from typing import Any


@pytest.fixture
def project(tmp_path: Path) -> Path:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	return create_project(tmp_path / "main")


def _decision(result: types.CallToolResult) -> object:
	assert result.structuredContent is not None, text(result)
	return result.structuredContent["decision"]


async def test_a_call_acts_on_the_checkout_its_caller_works_in(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr(sys, "argv", ["camas", "mcp"])
	red = add_worktree(project, project / ".claude" / "worktrees" / "red")
	green = add_worktree(project, tmp_path / "green")
	(red / "a.txt").write_text("BAD ugly")
	(green / "a.txt").write_text("ugly")
	(project / "a.txt").write_text("BAD")
	async with serving(project) as agent:
		in_red, in_green, in_main, unannounced = await asyncio.gather(
			agent.call("camas_gate", {}, red),
			agent.call("camas_gate", {}, green),
			agent.call("camas_gate", {}, project),
			agent.call("camas_gate", {}),
		)
	assert (_decision(in_red), _decision(in_green)) == ("block", "continue")
	assert (_decision(in_main), _decision(unannounced)) == ("block", "block")
	assert (red / "a.txt").read_text() == "BAD pretty"
	assert (green / "a.txt").read_text() == "pretty"
	assert text(in_red).endswith(f"Checkout: {red}")
	assert text(in_green).endswith(f"Checkout: {green}")
	assert "Checkout:" not in text(in_main)
	assert "Checkout:" not in text(unannounced)
	for command, result in (
		((Path(sys.executable).as_posix(), "-m", "camas"), in_red),
		(((Path.cwd() / "camas").as_posix(),), in_main),
	):
		assert f"Re-gate this scope: {shlex.join(command)} mcp gate" in text(result)


async def test_an_explicit_root_wins_over_the_callers_checkout(
	project: Path, tmp_path: Path
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "a.txt").write_text("BAD")
	async with serving(project) as agent:
		assert _decision(await agent.call("camas_gate", {"root": str(linked)}, project)) == "block"
		for root in (str(project), str(project / "tasks.py"), str(Path("..") / "main")):
			result = await agent.call("camas_gate", {"root": root}, linked)
			assert _decision(result) == "continue"
			assert "Checkout:" not in text(result)


async def test_relative_paths_start_at_the_root_whoever_calls(
	project: Path, tmp_path: Path
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "a.txt").write_text("BAD")
	(linked / "b.txt").write_text("BAD")
	(project / "a.txt").write_text("fine")
	async with serving(project) as agent:
		for caller in (None, project, linked):
			result = await agent.call(
				"camas_gate", {"root": str(linked), "paths": ["a.txt"]}, caller
			)
			assert _decision(result) == "block"
			assert "a.txt: BAD" in text(result)
			assert "b.txt" not in text(result)


async def test_a_root_elsewhere_is_refused(project: Path, tmp_path: Path) -> None:
	unrelated = create_project(tmp_path / "unrelated")
	async with serving(project) as agent:
		for root, why in (
			(str(unrelated), "is not in a checkout of this repository"),
			(str(tmp_path / "missing"), "does not exist"),
		):
			result = await agent.call("camas_list", {"root": root})
			assert result.isError
			assert f"root {root} {why}" in text(result)
			assert str(project) in text(result)
		not_a_path = await agent.call("camas_list", {"root": 3})
		assert not_a_path.isError
		assert "root must be a string" in text(not_a_path)


@pytest.mark.parametrize("in_git", [True, False])
async def test_the_rerun_of_a_red_gate_gates_the_same_scope_again(
	project: Path, tmp_path: Path, *, in_git: bool
) -> None:
	below = project / "sub"
	below.mkdir()
	(project / "a.txt").write_text("BAD")
	(project / "b.txt").write_text("ugly")
	if not in_git:
		(project / ".git").rename(tmp_path / "moved.git")
	async with serving(below) as agent:
		first = await agent.call("camas_gate", {"paths": ["a.txt"], "jobs": 1})
		assert first.structuredContent is not None
		rerun = first.structuredContent["rerun"]
		assert (rerun["paths"], rerun["jobs"]) == (["a.txt"], 1)
		again = await agent.call(
			"camas_gate", {name: value for name, value in rerun.items() if value is not None}
		)
	assert again.structuredContent is not None, text(again)
	assert (_decision(again), again.structuredContent["rerun"]) == ("block", rerun)
	assert (project / "b.txt").read_text() == "ugly"


async def test_a_gate_with_nothing_to_run_or_nothing_red_has_no_rerun(
	project: Path, tmp_path: Path
) -> None:
	(tmp_path / "out.txt").touch()
	(project / "a.txt").write_text("fine")
	async with serving(project) as agent:
		for path in ("../out.txt", "a.txt"):
			result = await agent.call("camas_gate", {"paths": [path]})
			assert result.structuredContent is not None
			assert (_decision(result), result.structuredContent["rerun"]) == ("continue", None)


async def test_a_caller_outside_the_repository_is_served_here(
	project: Path, tmp_path: Path
) -> None:
	async with serving(project) as agent:
		result = await agent.call("camas_gate", {}, tmp_path)
		assert _decision(result) == "continue"
		assert "Checkout:" not in text(result)


async def test_the_authoring_guide_needs_no_checkout(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	async with serving(project) as agent:
		listed = {tool.name: tool for tool in (await agent.client.list_tools()).tools}
		assert "Checkout:" not in text(await agent.call("camas_docs", {}, linked))
	assert "camas_hook" not in listed
	assert {
		name for name, tool in listed.items() if "root" not in tool.inputSchema["properties"]
	} == {"camas_docs"}


async def test_a_caller_in_this_checkout_starts_no_git(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def refuse(*args: Any, **kwargs: Any) -> None:
		raise AssertionError(args)

	monkeypatch.setattr(subprocess, "run", refuse)
	assert await route.destination(project, {}, project) == route.Here()
	assert await route.destination(project, {}, project / "x" / "..") == route.Here()


async def test_a_plain_server_drops_the_structured_reply(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	async with serving(project, compat=serve.Compat(emit_structured=False)) as agent:
		result = await agent.call("camas_gate", {}, linked)
	assert result.structuredContent is None
	assert text(result).endswith(f"Checkout: {linked}")


@pytest.mark.parametrize(
	"entry", [None, "camas", {"type": "http", "url": "http://localhost"}, {"command": ""}]
)
async def test_without_a_server_entry_the_call_is_an_error(
	project: Path, tmp_path: Path, entry: object
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	write_entry(project, entry)
	async with serving(project) as agent:
		result = await agent.call("camas_gate", {}, linked)
	assert result.isError
	assert "camas mcp init" in text(result)
	assert str(linked) in text(result)


async def test_without_an_mcp_json_the_call_is_an_error(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(project / ".mcp.json").unlink()
	async with serving(project) as agent:
		assert (await agent.call("camas_gate", {}, linked)).isError


async def test_a_project_below_the_servers_entry_is_served_in_the_worktree(
	project: Path, tmp_path: Path
) -> None:
	api = project / "packages" / "api"
	api.mkdir(parents=True)
	for name in ("tasks.py", "fix.py", "check.py"):
		(project / name).rename(api / name)
	write_entry(
		project,
		{"command": sys.executable, "args": ["-m", "camas", "mcp", "--root", "packages/api"]},
	)
	git(project, "add", ".")
	git(project, "commit", "-m", "packages")
	linked = add_worktree(project, tmp_path / "linked") / "packages" / "api"
	(linked / "a.txt").write_text("BAD")
	async with serving(api) as agent:
		result = await agent.call("camas_gate", {}, linked)
	assert _decision(result) == "block"
	assert text(result).endswith(f"Checkout: {linked}")
	assert result.structuredContent is not None
	assert result.structuredContent["warnings"][-1] == f"Checkout: {linked}"


async def test_a_task_does_not_inherit_the_project_its_server_was_told_to_serve(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""A `camas mcp` that a task starts elsewhere would serve that project instead of its own."""
	monkeypatch.delenv("CAMAS_PROJECT_DIR", raising=False)
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"code = 'import os, sys; sys.exit(os.environ.get(\"CAMAS_PROJECT_DIR\"))'\n"
		"_ = Config(default_task=Task(('python', '-c', code)))\n"
	)
	async with serving(project) as agent:
		assert _decision(await agent.call("camas_gate", {}, linked)) == "continue"


async def test_a_worktree_without_an_environment_is_an_error(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	write_program(project / ".venv" / "bin", "only-in-main")
	monkeypatch.setenv(
		"PATH", os.pathsep.join((str(project / ".venv" / "bin"), os.environ["PATH"]))
	)
	write_entry(project, {"command": "only-in-main", "args": []})
	async with serving(project) as agent:
		result = await agent.call("camas_gate", {}, linked)
	assert result.isError
	assert f"{linked} lacks 'only-in-main'" in text(result)
	assert "environment" in text(result)


@pytest.mark.parametrize(
	("code", "why"),
	[
		("raise SystemExit('no such module')", "did not start in {}: no such module"),
		(
			"import json, sys\n"
			"request = json.loads(sys.stdin.readline())\n"
			"result = {'protocolVersion': '2025-06-18', 'capabilities': {},"
			" 'serverInfo': {'name': 'fake', 'version': '0'}}\n"
			"print(json.dumps({'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)\n"
			"sys.stdin.readline(); sys.stdin.readline()",
			"was not run again.\nCheckout: {}",
		),
	],
)
async def test_a_failure_in_the_worktree_is_never_served_from_here(
	project: Path, tmp_path: Path, code: str, why: str
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	write_entry(project, {"command": sys.executable, "args": ["-c", code]})
	async with serving(project) as agent:
		result = await agent.call("camas_gate", {}, linked)
	assert result.isError
	assert why.format(linked) in text(result)
	assert "camas_gate: " not in text(result)


async def test_a_server_without_a_launch_serves_only_its_own_checkout(
	project: Path, tmp_path: Path
) -> None:
	from mcp.shared.memory import create_connected_server_and_client_session

	linked = add_worktree(project, tmp_path / "linked")
	session = serve.Session(serve.resolve_project(linked), linked, serve.Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		assert not (await client.call_tool("camas_gate", {"root": str(linked)})).isError
		refused = await client.call_tool("camas_gate", {"root": str(project)})
		assert refused.isError
		assert str(project) in text(refused)


def test_calls_that_never_arrive_are_forgotten() -> None:
	def meta(call: object) -> types.RequestParams.Meta:
		return types.RequestParams.Meta.model_validate({route.TOOL_USE_ID: call})

	callers = Callers({})
	for number in range(route.MAX_CALLERS + 1):
		callers.note(str(number), Path(str(number)))
	assert callers.take(meta("0")) is None
	assert callers.take(meta("1")) == Path("1")
	assert callers.take(meta("1")) is None
	assert callers.take(meta(["2"])) is None
	assert callers.take(None) is None
	assert len(callers.directories) == route.MAX_CALLERS - 1
