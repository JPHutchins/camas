# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import pytest

from camas import Parallel, Pipe, Sequential, Task
from camas.core.leaf_state import ChainLink
from camas.core.render import print_tree
from camas.core.traversal import flatten_leaves, reporting_units

pytestmark = pytest.mark.fast


def test_single_cmd() -> None:
	leaves = flatten_leaves(Task("echo hi"))
	assert len(leaves) == 1
	assert leaves[0].task.cmd == "echo hi"
	assert leaves[0].depth == 0
	assert leaves[0].is_last_chain == ()


def test_parallel() -> None:
	task = Parallel(Task("a"), Task("b"), Task("c"))
	leaves = flatten_leaves(task)
	assert [leaf.task.cmd for leaf in leaves] == ["a", "b", "c"]
	assert [leaf.depth for leaf in leaves] == [1, 1, 1]
	assert [leaf.is_last_chain for leaf in leaves] == [
		(ChainLink(False, True),),
		(ChainLink(False, True),),
		(ChainLink(True, True),),
	]


def test_sequential() -> None:
	task = Sequential(Task("a"), Task("b"))
	leaves = flatten_leaves(task)
	assert [leaf.task.cmd for leaf in leaves] == ["a", "b"]
	assert [leaf.is_last_chain for leaf in leaves] == [
		(ChainLink(False, False),),
		(ChainLink(True, False),),
	]


def test_nested_parallel_in_sequential() -> None:
	task = Sequential(Parallel(Task("a"), Task("b")), Task("c"))
	leaves = flatten_leaves(task)
	assert [leaf.task.cmd for leaf in leaves] == ["a", "b", "c"]
	assert [leaf.depth for leaf in leaves] == [2, 2, 1]
	assert [leaf.is_last_chain for leaf in leaves] == [
		(ChainLink(False, False), ChainLink(False, True)),
		(ChainLink(False, False), ChainLink(True, True)),
		(ChainLink(True, False),),
	]


def test_deeply_nested() -> None:
	task = Parallel(Sequential(Parallel(Task("a"), Task("b")), Task("c")), Task("d"))
	leaves = flatten_leaves(task)
	assert [leaf.task.cmd for leaf in leaves] == ["a", "b", "c", "d"]
	assert [leaf.depth for leaf in leaves] == [3, 3, 2, 1]


@pytest.mark.parametrize(
	("cmd", "expected_cmd"),
	[
		(Task("echo hello world"), "echo hello world"),
		(Task(("echo", "hello")), ("echo", "hello")),
		(Task("echo hi", name="greet"), "echo hi"),
	],
)
def test_leaf_task_reference(cmd: Task, expected_cmd: str | tuple[str, ...]) -> None:
	leaves = flatten_leaves(cmd)
	assert leaves[0].task.cmd == expected_cmd


def test_reporting_units_keep_each_pipe_whole_in_leaf_order() -> None:
	pipe = Pipe("b", "c")
	assert reporting_units(Sequential(Task("a"), Parallel(pipe, Task("d")))) == (
		Task("a"),
		pipe,
		Task("d"),
	)
	assert reporting_units(pipe) == (pipe,)


def test_print_tree(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("a", name="alpha"), Task("b", name="beta"))
	print_tree(task)
	captured = capsys.readouterr()
	assert "alpha" in captured.out
	assert "beta" in captured.out
	assert "┃ alpha" in captured.out
	assert "┃ beta" in captured.out


def test_print_tree_deeply_nested(capsys: pytest.CaptureFixture[str]) -> None:
	task = Sequential(Parallel(Task("a"), Task("b")), Task("c"))
	print_tree(task)
	captured = capsys.readouterr()
	assert "│ ┃ a" in captured.out
	assert "│ ┃ b" in captured.out
	assert "└─ c" in captured.out


def test_print_tree_parallel_of_sequential_nests_column(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(
		Sequential(Task("a"), Task("b"), name="left"),
		Sequential(Task("c"), Task("d"), name="right"),
	)
	print_tree(task)
	captured = capsys.readouterr()
	assert "┃ ├─ a" in captured.out
	assert "┃ └─ b" in captured.out
	assert "┃ └─ d" in captured.out


def test_print_tree_show_cmd_renders_cwd(capsys: pytest.CaptureFixture[str]) -> None:
	from pathlib import Path

	print_tree(Task("cargo test", cwd=Path("src-tauri")), show_cmd=True)
	captured = capsys.readouterr()
	assert "(cwd: src-tauri)" in captured.out


def test_print_tree_show_cmd_skips_cmd_when_matches_name(
	capsys: pytest.CaptureFixture[str],
) -> None:
	print_tree(Task("lint", name="lint"), show_cmd=True)
	captured = capsys.readouterr()
	assert captured.out.strip() == "lint"
