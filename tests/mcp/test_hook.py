# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""``SubagentStop`` sends a subagent back for its own residual, once, and for nothing else."""

from __future__ import annotations

import json
import shutil
import sys
from typing import TYPE_CHECKING

import pytest

from camas.mcp import hook, serve

from ..repositories import add_worktree, git
from .checkouts import RICH, create_project, serving, write_entry, write_transcript

if TYPE_CHECKING:
	from pathlib import Path


@pytest.fixture
def project(tmp_path: Path) -> Path:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	return create_project(tmp_path / "main")


async def test_a_red_worktree_blocks_its_subagent_once(project: Path, tmp_path: Path) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "a.txt").write_text("BAD ugly")
	async with serving(project) as agent:
		assert await agent.stop(linked) == {
			"decision": "block",
			"reason": f"camas: the gate is red in {linked}\n\n"
			"Residual (failing checks):\n  check (exit 1, raw)\n    a.txt: BAD",
		}
		assert await agent.stop(linked, blocked="true") == {}
	assert (linked / "a.txt").read_text() == "BAD pretty"


async def test_a_green_worktree_passes_while_the_main_checkout_is_red(
	project: Path, tmp_path: Path
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "a.txt").write_text("fine")
	(project / "a.txt").write_text("BAD")
	async with serving(project) as agent:
		assert await agent.stop(linked) == {}


async def test_an_untouched_worktree_is_not_gated(
	project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
	(project / "a.txt").write_text("BAD")
	git(project, "add", ".")
	git(project, "commit", "-m", "red")
	linked = add_worktree(project, tmp_path / "linked")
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
	own = add_worktree(project, tmp_path / "own")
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


async def test_an_unreadable_reply_does_not_trap_the_agent(
	project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	linked = add_worktree(project, tmp_path / "linked")
	(linked / "a.txt").write_text("BAD")
	answers_nothing = (
		"import json, sys\n"
		"for line in sys.stdin:\n"
		"\trequest = json.loads(line)\n"
		"\tresult = {'protocolVersion': '2025-06-18', 'capabilities': {}, 'content': [],"
		" 'serverInfo': {'name': 'fake', 'version': '0'}}\n"
		"\tif 'id' in request: print(json.dumps("
		"{'jsonrpc': '2.0', 'id': request['id'], 'result': result}), flush=True)\n"
	)
	write_entry(project, {"command": sys.executable, "args": ["-c", answers_nothing]})
	async with serving(project) as agent:
		assert await agent.stop(linked) == {}
	assert f"no gate in {linked}: 1 validation error" in capsys.readouterr().err


async def test_unknown_and_malformed_events_are_answered(project: Path) -> None:
	async with serving(project) as agent:
		assert await agent.hook() == {}
		assert await agent.hook(event="Stop", cwd=str(project)) == {}
		assert await agent.hook(event="PreToolUse", cwd=str(project), call=3) == {}
		assert await agent.hook(event="SubagentStop", cwd=str(project)) == {}


def test_edited_files_skips_what_it_cannot_read(tmp_path: Path) -> None:
	def line(kind: str, *blocks: object) -> str:
		return json.dumps({"type": kind, "message": {"content": blocks}})

	def use(name: str, **inputs: object) -> object:
		return {"type": "tool_use", "name": name, "input": inputs}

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
				json.dumps({"type": "assistant", "message": {"content": "plain"}}),
				json.dumps([1]),
				'{"type": "assist',
				"",
			)
		).encode()
		+ b"\xff\xfe\n"
		+ line("assistant", use("Write", file_path="/f")).encode()
	)
	assert hook.edited_files(transcript) == ("/a", "/b", "/c.ipynb", "/f")
	assert hook.edited_files(tmp_path) == ()
	assert hook.edited_files(tmp_path / "missing") == ()
