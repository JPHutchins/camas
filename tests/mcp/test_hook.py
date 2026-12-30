# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""``SubagentStop`` sends a subagent back for its own residual, once, and for nothing else."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from camas.mcp import hook, serve

from ..repositories import add_worktree, git
from .checkouts import RICH, create_project, serving, write_entry, write_transcript


@pytest.fixture
def project(tmp_path: Path) -> Path:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	return create_project(tmp_path / "main")


def _text_in(file: str) -> str:
	return Path(file).read_text()


async def test_a_red_worktree_blocks_its_subagent_once(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "agent-a1")
	(linked / "a.txt").write_text("BAD ugly")
	async with serving(project) as agent:
		stopped = await agent.stop(linked)
		assert stopped["decision"] == "block"
		text, log = stopped["reason"].split("\n    full log: ")
		assert text == (
			f"camas: the gate is red in {linked}\n\n"
			"Residual (failing checks):\n  check (exit 1, raw)\n    a.txt: BAD"
		)
		assert _text_in(log) == "a.txt: BAD\n"
		assert await agent.stop(linked, blocked="true") == {}
	assert (linked / "a.txt").read_text() == "BAD pretty"


async def test_a_red_check_with_a_name_that_is_not_text_blocks(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Parallel, Task\n"
		"_ = Config(default_task=Parallel(Task(('python', '-c', 'raise SystemExit(1)', 'caf\\udce9.py'))))\n",
		encoding="utf-8",
	)
	edits = write_transcript(tmp_path / "t.jsonl", tmp_path / "tasks.py")
	async with serving(tmp_path) as agent:
		stopped = await agent.stop(tmp_path, transcript=edits)
	assert stopped["decision"] == "block"
	assert "caf?" in stopped["reason"]


async def test_a_blocked_subagent_learns_that_the_fix_failed(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "agent-a1")
	(linked / "a.txt").write_text("BAD")
	(linked / "fix.py").write_text("raise SystemExit(3)")
	async with serving(project) as agent:
		assert "The fix (Config.agent.fix) failed" in (await agent.stop(linked))["reason"]


async def test_a_green_worktree_passes_while_the_main_checkout_is_red(
	project: Path, tmp_path: Path
) -> None:
	linked = add_worktree(project, tmp_path / "agent-a1")
	(linked / "a.txt").write_text("fine")
	(project / "a.txt").write_text("BAD")
	async with serving(project) as agent:
		assert await agent.stop(linked) == {}


async def test_a_broken_worktree_is_not_gated_on_the_main_checkouts_code(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(project / "src").mkdir()
	(project / "src" / "camas_test_module.py").write_text("works = True\n")
	(project / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"check = Task(('python', '-c', 'import camas_test_module as m; assert m.works'))\n"
		"_ = Config(default_task=check)\n"
	)
	git(project, "add", ".")
	git(project, "commit", "-m", "module")
	own = add_worktree(project, tmp_path / "agent-a1")
	(own / "src" / "camas_test_module.py").write_text("works = False\n")
	monkeypatch.setenv("PYTHONPATH", str(project / "src"))
	async with serving(project) as agent:
		assert "AssertionError" in (await agent.stop(own))["reason"]


async def test_an_untouched_worktree_is_not_gated(
	project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
	(project / "a.txt").write_text("BAD")
	git(project, "add", ".")
	git(project, "commit", "-m", "red")
	linked = add_worktree(project, tmp_path / "agent-a1")
	write_entry(project, {"command": sys.executable, "args": ["-c", "raise SystemExit('gated')"]})
	async with serving(project) as agent:
		assert await agent.stop(linked) == {}
		assert "gated" not in capfd.readouterr().err
		(linked / "b.txt").write_text("BAD")
		assert await agent.stop(linked) == {}
		assert "gated" in capfd.readouterr().err


@pytest.mark.parametrize("compat", [RICH, serve.Compat(emit_structured=False)])
async def test_in_a_shared_checkout_only_the_files_it_edited_count(
	project: Path, tmp_path: Path, compat: serve.Compat
) -> None:
	mine, other = project / "mine.txt", project / "other.txt"
	mine.write_text("fine")
	other.write_text("BAD")
	transcript = write_transcript(tmp_path / "t.jsonl", mine, tmp_path / "outside.txt")
	async with serving(project, compat=compat) as agent:
		assert await agent.stop(project) == {}
		assert await agent.stop(project, transcript=transcript) == {}
		mine.write_text("BAD")
		blocked = await agent.stop(project, transcript=transcript)
	assert f"camas: the gate is red in {project}\n" in blocked["reason"]
	assert "mine.txt: BAD" in blocked["reason"]
	assert "other.txt" not in blocked["reason"]


async def test_a_project_without_git_is_gated_on_the_files_edited_in_it(
	project: Path, tmp_path: Path
) -> None:
	(project / ".git").rename(tmp_path / "removed")
	(project / "sub").mkdir()
	mine, outside = project / "sub" / "mine.txt", tmp_path / "outside.txt"
	for file in (mine, outside, project / "other.txt"):
		file.write_text("BAD")
	async with serving(project) as agent:
		transcript = write_transcript(tmp_path / "outside.jsonl", outside)
		assert await agent.stop(project, transcript=transcript) == {}
		transcript = write_transcript(tmp_path / "both.jsonl", mine, outside)
		reason = (await agent.stop(project, transcript=transcript))["reason"]
	assert f"camas: the gate is red in {project}\n" in reason
	assert "mine.txt: BAD" in reason
	assert "outside.txt" not in reason
	assert "other.txt" not in reason


async def test_a_nested_worktree_is_not_taken_for_the_project_when_git_is_missing(
	project: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	nested = add_worktree(project, project / ".claude" / "worktrees" / "agent-a1")
	(nested / "a.txt").write_text("BAD")
	(project / "a.txt").write_text("BAD")

	def missing(directory: Path, *args: str) -> None:
		return None

	monkeypatch.setattr("camas.core.checkout.git_output", missing)
	async with serving(project) as agent:
		transcript = write_transcript(tmp_path / "nested.jsonl", nested / "a.txt")
		assert await agent.stop(nested, transcript=transcript) == {}
		transcript = write_transcript(tmp_path / "main.jsonl", project / "a.txt")
		assert "a.txt: BAD" in (await agent.stop(project, transcript=transcript))["reason"]


async def test_a_worktree_that_is_not_its_own_is_a_shared_checkout(
	project: Path, tmp_path: Path
) -> None:
	"""Claude Code starts a subagent in the main session's directory unless it isolates it."""
	feature = add_worktree(project, tmp_path / "feature")
	(feature / "half-done.txt").write_text("BAD")
	(feature / "mine.txt").write_text("fine")
	transcript = write_transcript(tmp_path / "t.jsonl", feature / "mine.txt")
	async with serving(project) as agent:
		assert await agent.stop(feature) == {}
		assert await agent.stop(feature, transcript=transcript) == {}
		(feature / "mine.txt").write_text("BAD")
		reason = (await agent.stop(feature, transcript=transcript))["reason"]
	assert "mine.txt: BAD" in reason
	assert "half-done.txt" not in reason


async def test_a_directory_below_the_top_of_its_worktree_is_still_its_own(
	project: Path, tmp_path: Path
) -> None:
	own = add_worktree(project, tmp_path / "agent-a1")
	(own / "sub").mkdir()
	(own / "a.txt").write_text("BAD")
	async with serving(project) as agent:
		assert "a.txt: BAD" in (await agent.stop(own / "sub"))["reason"]
		assert await agent.stop(own / "sub", agent="a2") == {}


async def test_a_refused_edit_is_no_edit(project: Path, tmp_path: Path) -> None:
	mine, refused = project / "mine.txt", project / "refused.txt"
	mine.write_text("fine")
	refused.write_text("BAD")
	transcript = write_transcript(tmp_path / "t.jsonl", mine, refused, refused=(refused,))
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=transcript) == {}


def write_a_missing_tool_beside(project: Path, other_exit: int | None) -> None:
	(project / "tasks.py").write_text(
		"from camas import Config, Parallel, Task\n"
		"check = Parallel(Task(('no-such-tool-anywhere',), name='missing')"
		+ (
			""
			if other_exit is None
			else f", Task(('python', '-c', 'raise SystemExit({other_exit})'), name='other')"
		)
		+ ")\n_ = Config(default_task=check)\n"
	)


@pytest.mark.parametrize("other_exit", [None, 127, 126])
async def test_a_check_whose_tool_is_missing_blocks_nobody(
	project: Path,
	tmp_path: Path,
	capsys: pytest.CaptureFixture[str],
	other_exit: int | None,
) -> None:
	write_a_missing_tool_beside(project, other_exit)
	transcript = write_transcript(tmp_path / "t.jsonl", project / "tasks.py")
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=transcript) == {}
	printed = capsys.readouterr().err
	assert f"could not gate {project}: " in printed
	assert "missing (exit 127, raw)" in printed


@pytest.mark.parametrize("other_exit", [1, 2])
async def test_a_missing_tool_beside_a_red_check_blocks(
	project: Path, tmp_path: Path, other_exit: int
) -> None:
	"""``uv run`` exits 2 when it can't find the tool."""
	write_a_missing_tool_beside(project, other_exit)
	transcript = write_transcript(tmp_path / "t.jsonl", project / "tasks.py")
	async with serving(project) as agent:
		reason = (await agent.stop(project, transcript=transcript))["reason"]
	assert "missing (exit 127, raw)" in reason
	assert f"other (exit {other_exit}, raw)" in reason


@pytest.mark.parametrize(("under", "runs"), [("100ms", 1), ("60s", 3)])
async def test_a_red_check_in_a_worktree_runs_again_only_when_it_fits_the_budget(
	project: Path, tmp_path: Path, under: str, runs: int
) -> None:
	(project / ".camas").mkdir()
	(project / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"code = \"import sys, time; open('runs.log', 'a').write('x'); time.sleep(0.2); sys.exit(1)\"\n"
		"_ = Config(default_task=Task(('python', '-c', code), name='check'))\n"
	)
	git(project, "commit", "-am", "slow")
	own = add_worktree(project, tmp_path / "agent-a1")
	(own / "a.txt").write_text("mine")
	async with serving(project) as agent:
		blocked = [bool(await agent.stop(own, under=under)) for _ in range(3)]
	assert (own / "runs.log").read_text() == "x" * runs
	assert blocked == [True] * runs + [False] * (3 - runs)


_UNSCOPED_FIX = (
	"from camas import Claude, Config, Task\n"
	"fix = Task(('python', '-c', \"import pathlib; pathlib.Path('unscoped.log').touch()\"),"
	" mutates=True) + Task(('python', 'fix.py', '{paths}'), paths='.', mutates=True)\n"
	"check = Task(('python', 'check.py', '{paths}'), paths='.')\n"
	"_ = Config(default_task=check, agent=Claude(fix=fix))\n"
)


async def test_a_shared_checkout_is_fixed_only_in_the_files_it_edited(
	project: Path, tmp_path: Path
) -> None:
	(project / "tasks.py").write_text(_UNSCOPED_FIX)
	mine, other = project / "mine.txt", project / "other.txt"
	mine.write_text("ugly")
	other.write_text("ugly")
	transcript = write_transcript(tmp_path / "t.jsonl", mine)
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=transcript) == {}
		assert (mine.read_text(), other.read_text()) == ("pretty", "ugly")
		assert not (project / "unscoped.log").exists()
		await agent.call("camas_gate", {"paths": ["mine.txt"]})
		assert (project / "unscoped.log").exists()


async def test_its_own_worktree_gets_the_whole_fix(project: Path, tmp_path: Path) -> None:
	(project / "tasks.py").write_text(_UNSCOPED_FIX)
	git(project, "commit", "-am", "fix")
	own = add_worktree(project, tmp_path / "agent-a1")
	(own / "a.txt").write_text("ugly")
	async with serving(project) as agent:
		assert await agent.stop(own) == {}
	assert (own / "a.txt").read_text() == "pretty"
	assert (own / "unscoped.log").exists()


async def test_an_edited_file_may_have_a_comma_in_its_name(project: Path, tmp_path: Path) -> None:
	mine = project / "a,b.txt"
	mine.write_text("BAD")
	(project / "b.txt").write_text("BAD")
	transcript = write_transcript(tmp_path / "t.jsonl", mine)
	async with serving(project) as agent:
		reason = (await agent.stop(project, transcript=transcript))["reason"]
	assert "    a,b.txt: BAD" in reason
	assert "    b.txt: BAD" not in reason


async def test_a_file_it_deleted_again_does_not_count(project: Path, tmp_path: Path) -> None:
	(project / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"check = Task(('python', '-c', 'import sys; sys.exit(str(sys.argv[1:]))', '{paths}'),"
		" paths='.')\n"
		"_ = Config(default_task=check)\n"
	)
	kept, deleted = project / "kept.txt", project / "deleted.txt"
	kept.touch()
	async with serving(project) as agent:
		only_deleted = write_transcript(tmp_path / "deleted.jsonl", deleted)
		assert await agent.stop(project, transcript=only_deleted) == {}
		both = write_transcript(tmp_path / "both.jsonl", kept, deleted)
		reason = (await agent.stop(project, transcript=both))["reason"]
	assert "kept.txt" in reason
	assert "deleted.txt" not in reason


async def test_every_checkout_it_edited_is_gated(project: Path, tmp_path: Path) -> None:
	own = add_worktree(project, tmp_path / "agent-a1")
	other = add_worktree(project, tmp_path / "other")
	for checkout in (own, other, project):
		(checkout / "a.txt").write_text("BAD")
		(checkout / "b.txt").write_text("BAD")
	transcript = write_transcript(
		tmp_path / "t.jsonl", own / "a.txt", other / "a.txt", project / "a.txt"
	)
	async with serving(project) as agent:
		reason = (await agent.stop(own, transcript=transcript))["reason"]
	assert [
		(checkout, reason.count(f"the gate is red in {checkout}\n"))
		for checkout in (own, other, project)
	] == [(own, 1), (other, 1), (project, 1)]
	assert (reason.count("a.txt: BAD"), reason.count("b.txt: BAD")) == (3, 1)


@pytest.mark.parametrize("agent_type", ["", "camas-lint-fixer-haiku", "camas-test-fixer"])
async def test_internal_agents_and_fixers_are_not_gated(
	project: Path, tmp_path: Path, agent_type: str
) -> None:
	(project / "a.txt").write_text("BAD")
	transcript = write_transcript(tmp_path / "t.jsonl", project / "a.txt")
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=transcript, agent_type=agent_type) == {}


async def test_a_gate_that_cannot_run_does_not_trap_the_agent(
	project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(project / "a.txt").write_text("BAD")
	(project / "tasks.py").write_text("raise RuntimeError('half-edited')")
	transcript = write_transcript(tmp_path / "t.jsonl", project / "a.txt")
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=transcript) == {}
		assert "half-edited" in capsys.readouterr().err
		assert await agent.stop(project, transcript=transcript, under="soon") == {}
		assert "soon" in capsys.readouterr().err
		assert "tasks.py" in str(await agent.call("camas_list", {}, project))


_ANSWERS = (
	"import json, sys\n"
	"for line in sys.stdin:\n"
	"\trequest = json.loads(line)\n"
	"\tresult = {{'protocolVersion': '2025-06-18', 'capabilities': {{}}, 'content': [],"
	" 'serverInfo': {{'name': 'fake', 'version': '0'}}, 'structuredContent': {verdict!r}}}\n"
	"\tif 'id' in request: print(json.dumps("
	"{{'jsonrpc': '2.0', 'id': request['id'], 'result': result}}), flush=True)\n"
)


async def test_an_unreadable_reply_does_not_trap_the_agent(
	project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	linked = add_worktree(project, tmp_path / "agent-a1")
	(linked / "a.txt").write_text("BAD")
	write_entry(project, {"command": sys.executable, "args": ["-c", _ANSWERS.format(verdict=None)]})
	async with serving(project) as agent:
		assert await agent.stop(linked) == {}
	assert f"could not gate {linked}: 1 validation error" in capsys.readouterr().err


async def test_a_reply_of_an_older_camas_still_blocks(
	project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	linked = add_worktree(project, tmp_path / "agent-a1")
	(linked / "a.txt").write_text("BAD")
	verdict: dict[str, object] = {
		"decision": "block",
		"residual_class": "needs_reasoning",
		"diagnostics": [{"name": "old", "exit_code": 1, "output_kind": "raw", "payload": "red"}],
		"rerun": {"paths": []},
	}
	write_entry(
		project, {"command": sys.executable, "args": ["-c", _ANSWERS.format(verdict=verdict)]}
	)
	async with serving(project) as agent:
		reason = (await agent.stop(linked))["reason"]
	assert "old (exit 1, raw)\n    red" in reason
	assert capsys.readouterr().err == ""


async def test_unknown_and_malformed_events_are_answered(project: Path) -> None:
	async with serving(project) as agent:
		assert await agent.hook() == {}
		assert await agent.hook(event="Stop", cwd=str(project)) == {}
		assert await agent.hook(event="PreToolUse", cwd=str(project), call=3) == {}
		assert await agent.hook(event="SubagentStop", cwd=str(project)) == {}


def test_edited_files_skips_what_it_cannot_read(tmp_path: Path) -> None:
	def line(kind: str, *blocks: object) -> str:
		return json.dumps({"type": kind, "message": {"content": blocks}})

	def use(name: str, call: str = "ok", **inputs: object) -> object:
		return {"type": "tool_use", "id": call, "name": name, "input": inputs}

	def result(call: str, **fields: object) -> object:
		return {"type": "tool_result", "tool_use_id": call, "content": "", **fields}

	transcript = tmp_path / "t.jsonl"
	transcript.write_bytes(
		"\n".join(
			(
				line("assistant", use("Edit", file_path="/a"), use("Edit", file_path="/a")),
				line("assistant", use("MultiEdit", file_path="/b"), "text", None),
				line("assistant", use("NotebookEdit", notebook_path="/c.ipynb")),
				line(
					"assistant", use("Edit"), use("Write", file_path=3), use("Bash", file_path="/d")
				),
				line("user", use("Edit", file_path="/e")),
				line("assistant", use("Edit", "bad", file_path="/g"), use("Edit", file_path="/h")),
				line("user", result("bad", is_error=True), result("ok", is_error=False)),
				line("user", result("ok"), result("other", is_error=True)),
				json.dumps({"type": "assistant", "message": {"content": "plain"}}),
				json.dumps([1]),
				'{"type": "assist',
				"",
			)
		).encode()
		+ b"\xff\xfe\n"
		+ line("assistant", use("Write", file_path="/f")).encode()
	)
	assert hook.edited_files(transcript) == ("/a", "/b", "/c.ipynb", "/h", "/f")
	assert hook.edited_files(tmp_path) == ()
	assert hook.edited_files(tmp_path / "missing") == ()
