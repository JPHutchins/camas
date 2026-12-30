# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import errno
import subprocess
import sys
import time
from typing import TYPE_CHECKING, Final

import pytest

from camas import Parallel, Sequential, Task
from camas.core import timings
from camas.core.completion import RunResult, TaskResult
from camas.core.file_lock import lock
from camas.core.scope import scoped_leaves
from camas.core.traversal import flatten_leaves
from camas.v0.completion import Errored, Finished, Skipped, Stopped

from ..repositories import add_worktree

if TYPE_CHECKING:
	from pathlib import Path


def cache_key(label: str, scope: int = 0) -> timings.CacheKey:
	"""The cache key for ``label`` at ``scope`` — whole-tree unless a test says otherwise."""
	return timings.CacheKey(label, scope)


def _result(*leaves: TaskResult, elapsed: float) -> RunResult:
	return RunResult(returncode=0, results=leaves, elapsed=elapsed)


def test_load_missing_is_empty(tmp_path: Path) -> None:
	assert timings.load(tmp_path) == {}


def test_ensure_camas_dir_creates_dir_and_gitignore(tmp_path: Path) -> None:
	camas = tmp_path / ".camas"
	timings.ensure_camas_dir(camas)
	assert camas.is_dir()
	assert (camas / ".gitignore").read_text(encoding="utf-8") == "*\n"
	timings.ensure_camas_dir(camas)
	assert (camas / ".gitignore").read_text(encoding="utf-8") == "*\n"


def test_record_run_writes_each_leaf(tmp_path: Path) -> None:
	timings.Observed(tmp_path, 0).record(
		_result(
			TaskResult("lint", Finished(0, 0.1, ())),
			TaskResult("test", Finished(0, 2.0, ())),
			elapsed=2.1,
		),
	)
	cache = timings.load(tmp_path)
	assert cache[cache_key("lint")] == timings.TaskTiming(elapsed_s=0.1, samples=1)
	assert cache[cache_key("test")] == timings.TaskTiming(elapsed_s=2.0, samples=1)


def test_record_averages_repeated_runs(tmp_path: Path) -> None:
	timings.record(tmp_path, [timings.Observation(cache_key("a"), 1.0, True)])
	timings.record(tmp_path, [timings.Observation(cache_key("a"), 3.0, True)])
	assert timings.load(tmp_path)[cache_key("a")] == timings.TaskTiming(elapsed_s=2.0, samples=2)


def test_record_counts_stopped_leaf(tmp_path: Path) -> None:
	timings.Observed(tmp_path, 0).record(
		_result(TaskResult("x", Stopped(130, 0.3, ())), elapsed=0.3)
	)
	assert timings.load(tmp_path)[cache_key("x")].elapsed_s == 0.3


def test_record_skips_run_with_no_timed_leaf(tmp_path: Path) -> None:
	timings.Observed(tmp_path, 0).record(_result(TaskResult("s", Skipped(1, "blk")), elapsed=0.0))
	assert timings.load(tmp_path) == {}
	assert not (tmp_path / timings.CACHE_NAME).exists()


def test_record_skips_errored_leaf(tmp_path: Path) -> None:
	timings.Observed(tmp_path, 0).record(
		_result(TaskResult("ghost", Errored(127, "no such file or directory: ghost")), elapsed=0.0),
	)
	assert timings.load(tmp_path) == {}
	assert not (tmp_path / timings.CACHE_NAME).exists()


def test_an_errored_leaf_is_no_observation() -> None:
	assert timings.observation_of(cache_key("x"), Errored(127, "no such file: x")) is None


def test_load_skips_malformed_lines(tmp_path: Path) -> None:
	(tmp_path / timings.CACHE_NAME).write_text(
		"0\ngood 1.0 2\ngarbage\nbad x 2\n", encoding="utf-8"
	)
	cache = timings.load(tmp_path)
	assert set(cache) == {cache_key("good")}
	assert cache[cache_key("good")] == timings.TaskTiming(1.0, 2)


def test_load_ignores_unversioned_cache(tmp_path: Path) -> None:
	(tmp_path / timings.CACHE_NAME).write_text("lint 1.0 2\n", encoding="utf-8")
	assert timings.load(tmp_path) == {}


def test_leaf_name_with_spaces_round_trips(tmp_path: Path) -> None:
	timings.record(
		tmp_path,
		[
			timings.Observation(cache_key("test [PY=3.13]"), 3.0, True),
			timings.Observation(cache_key("test [PY=3.12]"), 1.0, True),
		],
	)
	cache = timings.load(tmp_path)
	assert cache[cache_key("test [PY=3.13]")].elapsed_s == 3.0
	assert cache[cache_key("test [PY=3.12]")].elapsed_s == 1.0


def test_record_is_versioned(tmp_path: Path) -> None:
	timings.record(tmp_path, [timings.Observation(cache_key("lint"), 0.5, True)])
	assert (tmp_path / timings.CACHE_NAME).read_text(encoding="utf-8").startswith("1\n")


def test_estimate_leaf_uses_its_own_timing() -> None:
	cache = {cache_key("lint"): timings.TaskTiming(0.2, 1)}
	assert timings.estimate(Task("ruff", name="lint"), cache) == timings.Estimate(
		0.2, 1, "lint", 0.2
	)


def test_estimate_sequential_sums_children() -> None:
	cache = {cache_key("a"): timings.TaskTiming(1.0, 3), cache_key("b"): timings.TaskTiming(2.0, 1)}
	est = timings.estimate(Sequential(Task("x", name="a"), Task("y", name="b")), cache)
	assert est == timings.Estimate(elapsed_s=3.0, samples=1, slowest_leaf="b", slowest_s=2.0)


def test_estimate_parallel_takes_max() -> None:
	cache = {cache_key("a"): timings.TaskTiming(1.0, 2), cache_key("b"): timings.TaskTiming(2.0, 2)}
	est = timings.estimate(Parallel(Task("x", name="a"), Task("y", name="b")), cache)
	assert est == timings.Estimate(elapsed_s=2.0, samples=2, slowest_leaf="b", slowest_s=2.0)


def test_estimate_is_none_when_a_leaf_was_never_timed() -> None:
	cache = {cache_key("a"): timings.TaskTiming(1.0, 1)}
	assert timings.estimate(Sequential(Task("x", name="a"), Task("y", name="b")), cache) is None


def test_v1_malformed_rows_are_ignored(tmp_path: Path) -> None:
	(tmp_path / timings.CACHE_NAME).write_text(
		"1\ngood 1.0 2 0\ngarbage\nbad x 2 0\nbad 1.0 2 x\n", encoding="utf-8"
	)
	assert timings.load(tmp_path) == {cache_key("good"): timings.TaskTiming(1.0, 2)}


def test_v0_cache_reads_as_whole_tree_observations(tmp_path: Path) -> None:
	"""Upgrading keeps the estimates ``camas --list`` shows: every V0 row was, by construction, an
	unscoped run.
	"""
	(tmp_path / timings.CACHE_NAME).write_text("0\nlint 0.5 2\n", encoding="utf-8")
	assert timings.load(tmp_path) == {cache_key("lint"): timings.TaskTiming(0.5, 2)}


def test_observations_at_different_scopes_do_not_mix(tmp_path: Path) -> None:
	"""#224's poisoning: one whole-tree run used to drag the running mean the scoped gate read."""
	timings.record(
		tmp_path,
		[
			timings.Observation(cache_key("lint", 0), 100.0, True),
			timings.Observation(cache_key("lint", 1), 0.5, True),
		],
	)
	cache = timings.load(tmp_path)
	assert cache[cache_key("lint", 0)] == timings.TaskTiming(100.0, 1)
	assert cache[cache_key("lint", 1)] == timings.TaskTiming(0.5, 1)


def test_estimate_at_one_scope_ignores_anothers_observation() -> None:
	"""Only for a leaf whose cost can vary with the change — one that takes the paths."""
	scoped = Task("ruff {paths}", name="lint", paths=".")
	cache = {cache_key("lint", 0): timings.TaskTiming(100.0, 1)}
	assert timings.estimate(scoped, cache, ("a.py",)) is None
	assert timings.estimate(scoped, cache) is not None


def test_estimate_of_a_leaf_that_ignores_the_paths_reads_any_scope() -> None:
	"""#259 follow-through: a command with no ``{paths}`` runs identically whatever changed, so its
	one observation answers every scope instead of being re-learned per bucket.
	"""
	cache = {cache_key("lint", 0): timings.TaskTiming(100.0, 1)}
	assert timings.estimate(Task("ruff src", name="lint"), cache, ("a", "b", "c")) is not None


def test_record_observed_without_a_camas_dir_is_a_noop(tmp_path: Path) -> None:
	timings.record_observed(None, [timings.Observation(cache_key("lint"), 0.5, True)])
	timings.record_observed(
		tmp_path / "absent", [timings.Observation(cache_key("lint"), 0.5, True)]
	)
	assert not (tmp_path / "absent").exists()


def test_record_observed_swallows_a_write_failure(tmp_path: Path) -> None:
	"""The run these durations describe has already finished, so a cache that cannot be written must
	not raise into the ``Stop`` hook that most often produced them.
	"""
	(tmp_path / timings.CACHE_NAME).mkdir()
	timings.record_observed(tmp_path, [timings.Observation(cache_key("lint"), 0.5, True)])


def test_load_drops_a_corrupted_non_finite_row(tmp_path: Path) -> None:
	"""A ``nan`` would stick permanently — it propagates through the running mean and compares false
	against every budget, so the leaf is over budget forever and never runs to correct itself.
	"""
	(tmp_path / timings.CACHE_NAME).write_text(
		"1\ngood 1.0 2 0\npoisoned nan 1 0\nendless inf 1 0\nunsampled 1.0 0 0\n", encoding="utf-8"
	)
	assert timings.load(tmp_path) == {cache_key("good"): timings.TaskTiming(1.0, 2)}


def test_load_treats_invalid_utf8_as_an_empty_cache(tmp_path: Path) -> None:
	"""``load`` promises an unreadable file is an empty cache; invalid bytes raise
	``UnicodeDecodeError``, which is a ``ValueError`` and not an ``OSError``.
	"""
	(tmp_path / timings.CACHE_NAME).write_bytes(b"1\nlint 0.5 2 0\n\xff\xfe not utf-8\n")
	assert timings.load(tmp_path) == {}


def test_a_label_a_row_cannot_carry_is_dropped_rather_than_misread(tmp_path: Path) -> None:
	"""A newline in a label fragments its row, and the tail re-parses as a genuine-looking
	observation under a truncated label — so it is refused at the write instead.
	"""
	timings.record(
		tmp_path,
		[
			timings.Observation(cache_key("real"), 0.5, True),
			timings.Observation(cache_key("two\nlines 9.0 9 0"), 1.0, True),
			timings.Observation(cache_key("trailing "), 2.0, True),
			timings.Observation(cache_key(" "), 3.0, True),
		],
	)
	assert timings.load(tmp_path) == {cache_key("real"): timings.TaskTiming(0.5, 1)}


def test_observed_identities_align_with_the_scoped_run_order() -> None:
	"""The identities tuple is parallel to the leaves the scoped tree runs, in the same order —
	the invariant every caller that threads identities into run() relies on."""
	tree = Parallel(
		Sequential(Task("ruff check {paths}", paths="."), Task("mypy .", name="types")),
		Task("pytest", name="test"),
	)
	changed = ("src/app.py",)
	keying = timings.observed(None, tree, changed)
	assert keying.node is not None
	assert [info.task.cmd for info in flatten_leaves(keying.node)] == [
		s.cmd for _original, s in scoped_leaves(tree, changed)
	]
	assert keying.identities is not None
	assert len(keying.identities) == len(list(flatten_leaves(keying.node)))


def test_observed_with_no_paths_hands_back_the_resolved_tree() -> None:
	"""The tree ``observed`` hands back is what a caller renders — a whole-tree fix or gate response
	shows the executed command, not the author's ``{paths}`` template."""
	tree = Parallel(
		Task("ruff check --fix {paths}", paths="."),
		Task("mypy .", name="types"),
	)
	keying = timings.observed(None, tree, ())
	assert keying.node is not None
	assert [info.task.cmd for info in flatten_leaves(keying.node)] == [
		"ruff check --fix .",
		"mypy .",
	]
	assert keying.identities is not None
	assert len(keying.identities) == 2


def test_leaves_of_prefers_the_carried_identity_over_the_reported_label() -> None:
	"""A rewrite the identity was computed for (agent_format, passthrough) changes the reported
	label; the carried identity keeps the observation under the key a later budget reads."""
	key: Final = cache_key("ruff check .")
	result = _result(
		TaskResult(
			"claude-code-agent -- ruff check src/app.py",
			Finished(0, 1.5, ()),
			key,
		),
		elapsed=1.5,
	)
	assert timings.leaves_of(result, 0) == [timings.Observation(key, 1.5, True)]


def test_leaves_of_without_identity_keys_by_the_reported_label() -> None:
	result = _result(
		TaskResult("mypy .", Finished(0, 1.5, ())),
		elapsed=1.5,
	)
	assert timings.leaves_of(result, 2) == [timings.Observation(cache_key("mypy .", 2), 1.5, True)]


def test_a_linked_worktree_shares_the_main_worktrees_timings(
	repository: Path, tmp_path: Path
) -> None:
	main = repository / "project" / ".camas"
	main.mkdir()
	linked = add_worktree(repository, tmp_path / "linked") / "project" / ".camas"
	timings.record(main, [timings.Observation(cache_key("a"), 3.0, True)])
	assert timings.load(linked) == {cache_key("a"): timings.TaskTiming(3.0, 1)}
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 1.0, True)])
	assert timings.load(main) == {cache_key("a"): timings.TaskTiming(2.0, 2)}
	assert not linked.exists()


def test_a_slow_run_in_a_linked_worktree_never_raises_a_shared_estimate(
	repository: Path, tmp_path: Path
) -> None:
	main = repository / ".camas"
	main.mkdir()
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	timings.record(main, [timings.Observation(cache_key("mypy"), 1.0, True)] * 10)
	timings.record_observed(
		linked,
		[
			timings.Observation(cache_key("mypy"), 90.0, True),
			timings.Observation(cache_key("new"), 90.0, True),
		],
	)
	assert timings.load(main) == {
		cache_key("mypy"): timings.TaskTiming(1.0, 10),
		cache_key("new"): timings.TaskTiming(90.0, 1),
	}
	timings.record_observed(main, [timings.Observation(cache_key("mypy"), 12.0, True)])
	assert timings.load(main)[cache_key("mypy")] == timings.TaskTiming(2.0, 11)


@pytest.mark.skipif(sys.platform == "win32", reason="Windows restricts symbolic links")
def test_a_linked_worktree_whose_camas_dir_is_a_link_to_the_main_one_is_still_linked(
	repository: Path, tmp_path: Path
) -> None:
	main = repository / ".camas"
	main.mkdir()
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	linked.symlink_to(main)
	timings.record(main, [timings.Observation(cache_key("mypy"), 1.0, True)])
	timings.record_observed(linked, [timings.Observation(cache_key("mypy"), 90.0, True)])
	assert timings.load(linked) == {cache_key("mypy"): timings.TaskTiming(1.0, 1)}


@pytest.mark.parametrize("ended", [Finished(1, 0.3, ()), Stopped(130, 0.3, ())])
@pytest.mark.parametrize("known", [(), (timings.Observation(cache_key("pytest"), 60.0, True),)])
def test_a_fast_failure_in_a_linked_worktree_changes_no_shared_estimate(
	repository: Path,
	tmp_path: Path,
	ended: Finished | Stopped,
	known: tuple[timings.Observation, ...],
) -> None:
	main = repository / ".camas"
	main.mkdir()
	timings.record(main, known)
	before = timings.load(main)
	failure = _result(TaskResult("pytest", ended), elapsed=0.3)
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	timings.Observed(linked, 0).record(failure)
	assert timings.load(main) == before
	timings.Observed(main, 0).record(failure)
	assert timings.load(main) != before


def test_a_failure_in_a_linked_worktree_is_a_first_estimate_only_beyond_its_budget(
	repository: Path, tmp_path: Path
) -> None:
	main = repository / ".camas"
	main.mkdir()
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	timings.record(main, [timings.Observation(cache_key("timed"), 1.0, True)])
	timings.record_observed(
		linked,
		[
			timings.Observation(cache_key(label), elapsed_s, False)
			for label, elapsed_s in (("timed", 9.0), ("slow", 9.0), ("fast", 0.1))
		],
		budget_s=5.0,
	)
	assert timings.load(main) == {
		cache_key("timed"): timings.TaskTiming(1.0, 1),
		cache_key("slow"): timings.TaskTiming(9.0, 1),
	}


def test_a_linked_worktree_folds_every_run_into_a_cache_of_its_own(
	repository: Path, tmp_path: Path
) -> None:
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	linked.mkdir()
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 1.0, True)])
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 3.0, True)])
	assert timings.load(linked) == {cache_key("a"): timings.TaskTiming(2.0, 2)}


RECORD = """
import sys
from pathlib import Path
from camas.core import file_lock, timings
file_lock.WRITER_WAIT_S = float("inf")
print("ready", flush=True)
sys.stdin.readline()
for label in sys.argv[2:]:
	timings.record_observed(Path(sys.argv[1]), [timings.Observation(timings.CacheKey(label, 0), 1.0, True)])
"""


def test_processes_recording_at_the_same_moment_keep_every_label(tmp_path: Path) -> None:
	labels = [[f"task-{process}-{run}" for run in range(20)] for process in range(4)]
	recorders = [
		subprocess.Popen(
			[sys.executable, "-c", RECORD, str(tmp_path), *own],
			stdin=subprocess.PIPE,
			stdout=subprocess.PIPE,
			text=True,
		)
		for own in labels
	]
	try:
		for recorder in recorders:
			assert recorder.stdout is not None
			assert recorder.stdout.readline() == "ready\n"
		for recorder in recorders:
			assert recorder.stdin is not None
			recorder.stdin.write("go\n")
			recorder.stdin.flush()
		deadline = time.monotonic() + 300
		for recorder in recorders:
			recorder.communicate(timeout=deadline - time.monotonic())
	finally:
		for recorder in recorders:
			recorder.kill()
			recorder.wait()
	assert [recorder.returncode for recorder in recorders] == [0] * len(recorders)
	assert set(timings.load(tmp_path)) == {cache_key(label) for own in labels for label in own}


def test_a_lock_held_too_long_loses_the_samples_and_leaves_the_file_as_it_was(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	timings.record(tmp_path, [timings.Observation(cache_key("a"), 1.0, True)])
	monkeypatch.setattr("camas.core.file_lock.WRITER_WAIT_S", 0.05)
	monkeypatch.setattr("camas.core.file_lock.READER_WAIT_S", 0.05)
	with (tmp_path / timings.CACHE_NAME).open("r+", encoding="utf-8") as holder:
		lock(holder, exclusive=True)
		timings.record_observed(tmp_path, [timings.Observation(cache_key("a"), 3.0, True)])
		assert timings.load(tmp_path) == {cache_key("a"): timings.TaskTiming(1.0, 1)}
	timings.record_observed(tmp_path, [timings.Observation(cache_key("a"), 3.0, True)])
	assert timings.load(tmp_path) == {cache_key("a"): timings.TaskTiming(2.0, 2)}


@pytest.mark.skipif(sys.platform == "win32", reason="flock is POSIX")
def test_a_network_drive_that_denies_a_held_lock_is_waited_for(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def held(*args: object) -> None:
		raise PermissionError(errno.EACCES, "Permission denied")

	monkeypatch.setattr("camas.core.file_lock.WRITER_WAIT_S", 0.05)
	monkeypatch.setattr("fcntl.flock", held)
	timings.record_observed(tmp_path, [timings.Observation(cache_key("a"), 1.0, True)])
	assert timings.load(tmp_path) == {}


def test_a_filesystem_without_locks_still_records(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def unsupported(*args: object) -> None:
		raise OSError(errno.EINVAL, "Invalid argument")

	monkeypatch.setattr("msvcrt.locking" if sys.platform == "win32" else "fcntl.flock", unsupported)
	timings.record_observed(tmp_path, [timings.Observation(cache_key("a"), 1.0, True)])
	timings.record_observed(tmp_path, [timings.Observation(cache_key("a"), 3.0, True)])
	assert timings.load(tmp_path) == {cache_key("a"): timings.TaskTiming(2.0, 2)}


def test_a_linked_worktree_prefers_the_main_worktrees_timings_to_its_own(
	repository: Path, tmp_path: Path
) -> None:
	main = repository / ".camas"
	main.mkdir()
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	linked.mkdir()
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 1.0, True)])
	assert list(linked.iterdir()) == []
	assert timings.shared_camas_dir(linked) == main


def test_a_linked_worktree_keeps_its_own_timings_until_the_main_one_has_a_camas_dir(
	repository: Path, tmp_path: Path
) -> None:
	linked = add_worktree(repository, tmp_path / "linked") / ".camas"
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 1.0, True)])
	assert not linked.exists()
	linked.mkdir()
	timings.record_observed(linked, [timings.Observation(cache_key("a"), 1.0, True)])
	assert (linked / timings.CACHE_NAME).is_file()
	assert not (repository / ".camas").exists()
	(repository / ".camas").mkdir()
	assert timings.shared_camas_dir(linked) == repository / ".camas"


def test_only_a_linked_worktree_starts_git_to_find_its_timings(
	repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def no_git(*args: object, **kwargs: object) -> None:
		raise AssertionError("git was started")

	monkeypatch.setattr("camas.core.checkout.subprocess.run", no_git)
	for camas_dir in (repository / ".camas", tmp_path / "outside" / ".camas"):
		assert timings.shared_camas_dir(camas_dir) == camas_dir
