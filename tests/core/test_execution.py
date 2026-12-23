# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import os
import re
import signal
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from subprocess import DEVNULL
from typing import TYPE_CHECKING, Final

import pytest

from camas import Parallel, Pipe, Sequential, Task
from camas.core.execution import (
	SIGINT_DEATH_SIGNATURES,
	Interrupts,
	RunContext,
	await_run,
	recovered_results,
	resolve_program,
	restore_tty,
	run,
	run_cmd,
	spawn_cwd,
	spawn_error_message,
	start_error_message,
	step_interrupt,
	suppress_ctrl_c_echo,
	unusable_cwd,
)
from camas.core.leaf_state import KILL_PRESSES
from camas.core.timings import CacheKey
from camas.core.unwind import KILL_DEATH_RC, KILL_SIGNAL
from camas.v0.completion import INTERRUPT_RC, NOT_FOUND_RC, Errored, Finished, Skipped, Stopped
from camas.v0.leaf_state import Completed, Interrupting, LeafState, Running, Waiting
from camas.v0.task_event import CompletedEvent, OutputEvent, StartedEvent

from ..children import FakeChild

if TYPE_CHECKING:
	import subprocess
	from collections.abc import Sequence
	from typing import Any

	from camas.core.completion import RunResult, TaskResult
	from camas.core.unwind import Child, Signalable
	from camas.v0.task import TaskNode
	from camas.v0.task_event import TaskEvent

pytestmark = pytest.mark.usefixtures("fakes_get_their_signals")


def test_force_color_injected_in_subprocess(unforced_color: None) -> None:
	task = Task(
		("python", "-c", "import os,sys; sys.exit(0 if os.environ.get('FORCE_COLOR')=='1' else 1)")
	)
	assert asyncio.run(run(task)).returncode == 0


def test_no_color_suppresses_force_color(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("NO_COLOR", "1")
	task = Task(
		("python", "-c", "import os,sys; sys.exit(0 if 'FORCE_COLOR' not in os.environ else 1)")
	)
	assert asyncio.run(run(task)).returncode == 0


_NESTED_COLOR_PROBE = (
	"import subprocess, sys; "
	"child = subprocess.run([sys.executable, '-c', "
	'\'import os; print(bool({"FORCE_COLOR", "CLICOLOR_FORCE"} & set(os.environ)))\'], '
	"capture_output=True, text=True); "
	"sys.exit(0 if child.stdout.strip() == 'False' else 1)"
)
"""A leaf that spawns a command and captures its stdout — the shape whose plain-text assertion
the forced color breaks (a Rust ``assert_cmd`` test, here in python)."""


@pytest.mark.parametrize(
	"node",
	[
		Task(""),
		Task("  "),
		Task(()),
		Task(("",)),
		Task('""'),
		Task("", cwd="no-such-dir-camas-327"),
		Parallel(Task("{CMD}"), matrix={"CMD": ("",)}),
		Parallel(Task(("{CMD}",)), matrix={"CMD": ("",)}),
		Pipe(Task(("python", "-c", "pass")), Task("")),
	],
	ids=(
		"empty",
		"blank",
		"empty-argv",
		"empty-program",
		"quoted-empty",
		"empty-with-a-missing-cwd",
		"emptied-by-matrix",
		"program-emptied-by-matrix",
		"empty-pipe-stage",
	),
)
async def test_an_empty_command_is_an_errored_leaf_not_a_crash(node: TaskNode) -> None:
	"""A command that resolves to no arguments fails its own leaf, whether it was written empty
	or emptied by matrix substitution (#327)."""
	result = await run(node, jobs=1)
	assert result.returncode != 0
	errored = [r.completion for r in result.results if isinstance(r.completion, Errored)]
	assert [e.message for e in errored] == ["empty command"]


_NUL: Final = r"could not start command: .*embedded null (byte|character).*"
"""POSIX rejects a NUL as a byte, Windows as a character."""


@pytest.mark.parametrize(
	("node", "message"),
	[
		(Task("echo \x00hi"), _NUL),
		(Task(("python", "-c", "pass", "a\x00b")), _NUL),
		(Task(("pyth\x00on",)), _NUL),
		(Task(("python", "-c", "pass"), env={"X": "a\x00b"}), _NUL),
		(Task(("python", "-c", "pass"), env={"X\x00Y": "1"}), _NUL),
		(Task(("python", "-c", "pass"), cwd="a\x00b"), _NUL),
		(
			Task(("python", "-c", "pass"), env={"FOO=BAR": "x"}),
			"could not start command: illegal environment variable name",
		),
		(Task(("python", "-c", "pass"), cwd="\ud800"), ".+"),
		(Task(("\ud800",)), ".+"),
		(Pipe(Task(("python", "-c", "pass")), Task("echo \x00hi")), _NUL),
		(
			Pipe(
				Task(("python", "-c", "pass")), Task("echo \x00hi"), Task(("python", "-c", "pass"))
			),
			_NUL,
		),
	],
	ids=(
		"nul-in-string-cmd",
		"nul-in-argument",
		"nul-in-program",
		"nul-in-env-value",
		"nul-in-env-key",
		"nul-in-cwd",
		"equals-in-env-key",
		"surrogate-in-cwd",
		"surrogate-in-program",
		"last-pipe-stage",
		"middle-pipe-stage",
	),
)
async def test_an_input_no_spawn_accepts_is_an_errored_leaf_not_a_crash(
	node: TaskNode, message: str
) -> None:
	"""A command, env, or cwd the OS or ``subprocess`` rejects fails its own leaf (#349). A lone
	surrogate is rejected on POSIX and merely names a missing file on Windows; either way the
	leaf errors."""
	result = await run(node, jobs=1)
	assert result.returncode != 0
	errored = [r.completion for r in result.results if isinstance(r.completion, Errored)]
	assert len(errored) == 1
	assert re.fullmatch(message, errored[0].message)


@pytest.mark.parametrize(
	("node", "message"),
	[
		(Task('"'), "malformed command: no closing quotation"),
		(Task("echo 'quoted"), "malformed command: no closing quotation"),
		(Task("echo \\"), "malformed command: no escaped character"),
		(Task('"', cwd="no-such-dir-camas-347"), "malformed command: no closing quotation"),
		(
			Pipe(Task(("python", "-c", "pass")), Task("echo 'quoted")),
			"malformed command: no closing quotation",
		),
	],
	ids=("lone-quote", "unclosed-quote", "trailing-escape", "with-a-missing-cwd", "pipe-stage"),
)
async def test_a_malformed_command_is_an_errored_leaf_not_a_crash(
	node: TaskNode, message: str
) -> None:
	"""A string command ``shlex`` cannot split fails its own leaf with the reason (#347)."""
	result = await run(node, jobs=1)
	assert result.returncode != 0
	errored = [r.completion for r in result.results if isinstance(r.completion, Errored)]
	assert [e.message for e in errored] == [message]


@pytest.mark.parametrize(
	("program", "line"),
	[
		("import sys; sys.stdout.buffer.write(b'x' * 200_000 + b'\\n')", b"x" * 200_000 + b"\n"),
		("import sys; sys.stdout.write('y' * 200_000)", b"y" * 200_000),
	],
	ids=("newline", "no-newline"),
)
async def test_a_line_past_the_stream_limit_arrives_whole(program: str, line: bytes) -> None:
	"""A line longer than asyncio's 64 KiB stream limit is the leaf's output, not a crash (#342),
	with or without its trailing newline."""
	from camas.v0.completion import Finished

	result = await run(Task(("python", "-c", program)))
	assert result.returncode == 0
	completion = result.results[0].completion
	assert isinstance(completion, Finished)
	assert completion.output == (line,)


async def test_leaf_color_false_leaves_the_color_decision_to_the_environment(
	unforced_color: None,
) -> None:
	task = Task(
		(
			"python",
			"-c",
			"import os,sys; sys.exit(0 if not {'FORCE_COLOR', 'CLICOLOR_FORCE'} & set(os.environ)"
			" else 1)",
		)
	)
	assert (await run(task, leaf_color=False)).returncode == 0


async def test_forced_color_reaches_a_command_the_leaf_itself_spawns(
	unforced_color: None,
) -> None:
	"""Why the switch exists: the forcing env is inherited, so it colors a nested command whose
	stdout the leaf captured for itself, not just the output camas renders.
	"""
	task = Task(("python", "-c", _NESTED_COLOR_PROBE))
	assert (await run(task)).returncode == 1
	assert (await run(task, leaf_color=False)).returncode == 0


async def test_an_explicit_force_survives_leaf_color_false(unforced_color: None) -> None:
	"""``leaf_color=False`` stops camas forcing; it does not overrule a leaf that asks for color."""
	task = Task(
		(
			"python",
			"-c",
			"import os,sys; sys.exit(0 if os.environ.get('FORCE_COLOR') == '1' else 1)",
		),
		env={"FORCE_COLOR": "1"},
	)
	assert (await run(task, leaf_color=False)).returncode == 0


def test_single_cmd_success() -> None:
	assert asyncio.run(run(Task(("python", "-c", "pass")))).returncode == 0


def test_zero_leaf_run_effects_do_not_crash(tmp_path: Path) -> None:
	pytest.importorskip("msgspec")
	from camas.effect.ctrf import Ctrf
	from camas.effect.summary import Summary
	from camas.effect.termtree import Termtree
	from camas.effect.timings import Timings

	task = Parallel(Task("echo hi", name="x"), name="g", matrix={"X": ()})
	effects = (
		Ctrf(path=str(tmp_path / "ctrf.json")),
		Summary(),
		Termtree(frame_interval_ms=50),
		Timings(camas_dir=tmp_path),
	)
	result = asyncio.run(run(task, effects=effects, interactive=False))
	assert result.returncode == 0
	assert result.results == ()


def test_single_cmd_failure() -> None:
	assert asyncio.run(run(Task(("python", "-c", "raise SystemExit(1)")))).returncode == 1


def test_cmd_string_form() -> None:
	assert asyncio.run(run(Task("python -c pass"))).returncode == 0


def test_cmd_env_passed() -> None:
	task = Task(
		(
			"python",
			"-c",
			"import os; raise SystemExit(0 if os.environ.get('MY_VAR')=='42' else 1)",
		),
		env={"MY_VAR": "42"},
	)
	assert asyncio.run(run(task)).returncode == 0


@pytest.mark.parametrize(
	("returncodes", "expected_exit"),
	[
		((0, 0, 0), 0),
		((0, 1, 0), 1),
		((1, 1, 1), 1),
	],
)
def test_parallel_returncodes(returncodes: tuple[int, ...], expected_exit: int) -> None:
	task = Parallel(
		*(
			Task(("python", "-c", f"raise SystemExit({rc})"), name=f"t{i}")
			for i, rc in enumerate(returncodes)
		)
	)
	assert asyncio.run(run(task)).returncode == expected_exit


@pytest.mark.parametrize(
	("returncodes", "expected_exit"),
	[
		((0, 0, 0), 0),
		((1, 0, 0), 1),
		((0, 2, 0), 1),
		((0, 0, 1), 1),
	],
)
def test_sequential_returncodes(returncodes: tuple[int, ...], expected_exit: int) -> None:
	task = Sequential(
		*(
			Task(("python", "-c", f"raise SystemExit({rc})"), name=f"t{i}")
			for i, rc in enumerate(returncodes)
		)
	)
	assert asyncio.run(run(task)).returncode == expected_exit


def test_nested_parallel_in_sequential() -> None:
	task = Sequential(
		Parallel(
			Task(("python", "-c", "pass"), name="p1"), Task(("python", "-c", "pass"), name="p2")
		),
		Task(("python", "-c", "pass"), name="after"),
	)
	assert asyncio.run(run(task)).returncode == 0


def test_nested_sequential_in_parallel() -> None:
	task = Parallel(
		Sequential(
			Task(("python", "-c", "pass"), name="s1"), Task(("python", "-c", "pass"), name="s2")
		),
		Task(("python", "-c", "pass"), name="par"),
	)
	assert asyncio.run(run(task)).returncode == 0


def test_deeply_nested() -> None:
	task = Sequential(
		Parallel(
			Sequential(
				Task(("python", "-c", "pass"), name="deep1"),
				Task(("python", "-c", "pass"), name="deep2"),
			),
			Task(("python", "-c", "pass"), name="shallow"),
		),
		Task(("python", "-c", "pass"), name="final"),
	)
	assert asyncio.run(run(task)).returncode == 0


def test_matrix_env_reaches_subprocess() -> None:
	task = Parallel(
		Task(
			(
				"python",
				"-c",
				"import os; raise SystemExit(0 if os.environ.get('X')=='1' else 1)",
			),
		),
		matrix={"X": ("1",)},
	)
	assert asyncio.run(run(task)).returncode == 0


def test_matrix_substitution_in_cmd() -> None:
	task = Parallel(
		Task(
			(
				"python",
				"-c",
				"import sys; raise SystemExit(0 if '{V}' == 'hello' else 1)",
			),
		),
		matrix={"V": ("hello",)},
	)
	assert asyncio.run(run(task)).returncode == 0


_MEET_THE_OTHERS = """\
import pathlib, sys, time
here, *everyone = map(pathlib.Path, sys.argv[1:])
here.touch()
give_up = time.monotonic() + 30
while not all(path.exists() for path in everyone):
    if time.monotonic() > give_up:
        sys.exit("the others never started")
    time.sleep(0.01)
"""


async def test_parallel_concurrency(tmp_path: Path) -> None:
	"""No child can succeed until all of them have started."""
	everyone = tuple(str(tmp_path / name) for name in "abc")
	result = await run(
		Parallel(*(Task(("python", "-c", _MEET_THE_OTHERS, here, *everyone)) for here in everyone))
	)
	assert [r.completion.returncode for r in result.results] == [0, 0, 0]


def test_jobs_cap_serializes_parallel() -> None:
	task = Parallel(
		*(Task(("python", "-c", "import time; time.sleep(0.3)"), name=f"t{i}") for i in range(3))
	)
	start = time.perf_counter()
	asyncio.run(run(task, jobs=1))
	elapsed = time.perf_counter() - start
	assert elapsed >= 0.8, f"unbounded dispatch would take about 0.3s, took {elapsed}"


def test_jobs_cap_preserves_results() -> None:
	task = Parallel(
		Task(("python", "-c", "pass"), name="a"),
		Task(("python", "-c", "raise SystemExit(1)"), name="b"),
		Task(("python", "-c", "pass"), name="c"),
	)
	result = asyncio.run(run(task, jobs=2))
	assert result.returncode == 1
	assert len(result.results) == 3


@pytest.mark.parametrize("bad", [0, -1])
def test_jobs_below_one_rejected(bad: int) -> None:
	with pytest.raises(ValueError, match="jobs must be >= 1"):
		asyncio.run(run(Task(("python", "-c", "pass")), jobs=bad))


def test_sequential_ordering() -> None:
	task = Sequential(
		Task(("python", "-c", "import time; time.sleep(0.1)"), name="a"),
		Task(("python", "-c", "import time; time.sleep(0.1)"), name="b"),
	)
	start = time.perf_counter()
	asyncio.run(run(task))
	elapsed = time.perf_counter() - start
	assert elapsed >= 0.2


def test_task_with_stdout_output() -> None:
	task = Task(("python", "-c", "print('hello world')"), name="printer")
	result = asyncio.run(run(task))
	assert result.returncode == 0
	assert any(
		b"hello world" in line
		for r in result.results
		if isinstance(r.completion, Finished)
		for line in r.completion.output
	)


def test_nonexistent_executable_errors_without_traceback() -> None:
	task = Task(("camas-does-not-exist-xyz", "--flag"), name="ghost")
	result = asyncio.run(run(task))
	assert result.returncode == 1
	assert len(result.results) == 1
	completion = result.results[0].completion
	assert isinstance(completion, Errored)
	assert completion.returncode == NOT_FOUND_RC
	assert "camas-does-not-exist-xyz" in completion.message


def test_sequential_skips_sibling_after_nonexistent_executable() -> None:
	task = Sequential(
		Task(("camas-does-not-exist-xyz",), name="ghost"),
		Task(("python", "-c", "pass"), name="after"),
	)
	result = asyncio.run(run(task))
	assert result.returncode == 1
	by_name = {r.name: r.completion for r in result.results}
	assert isinstance(by_name["ghost"], Errored)
	assert by_name["after"] == Skipped(NOT_FOUND_RC, "ghost")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX exec-permission semantics")
def test_non_executable_file_errors_without_traceback(tmp_path: Path) -> None:
	script = tmp_path / "not_executable.sh"
	script.write_text("#!/bin/sh\necho hi\n", encoding="utf-8")
	script.chmod(0o644)
	result = asyncio.run(run(Task((str(script),), name="denied")))
	assert result.returncode == 1
	completion = result.results[0].completion
	assert isinstance(completion, Errored)
	assert completion.returncode == NOT_FOUND_RC
	assert "permission denied" in completion.message.lower()
	assert str(script) in completion.message


def test_missing_cwd_errors_naming_the_directory_not_the_executable(tmp_path: Path) -> None:
	missing = tmp_path / "does-not-exist"
	task = Task(("python", "-c", "pass"), name="lost", cwd=missing)
	result = asyncio.run(run(task))
	assert result.returncode == 1
	completion = result.results[0].completion
	assert isinstance(completion, Errored)
	assert completion.returncode == NOT_FOUND_RC
	assert completion.message.endswith(str(missing))


def test_spawn_error_names_the_cwd_when_the_os_named_no_path(tmp_path: Path) -> None:
	"""The Windows shape, which no Linux run reaches: ``OSError(267)`` "The directory name is
	invalid" with ``filename`` unset, where the cwd is the only thing that can name the failure.
	A fresh ``tmp_path`` child cannot exist, so the answer does not depend on the cwd the suite
	happens to run from.
	"""
	missing = tmp_path / "gone"
	message = spawn_error_message(OSError(267, "The directory name is invalid"), "python", missing)
	assert message == f"the directory name is invalid: {missing}"


def test_unusable_cwd_answers_none_when_the_cwd_cannot_be_inspected(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""``Path.is_dir`` raises ``PermissionError`` on 3.10 through 3.13 when a parent has lost search
	permission (3.14 returns False instead). This runs while a spawn failure is already being
	reported, so it answers rather than raises, and the message falls back to the executable.
	"""

	def denied(_self: Path) -> bool:
		raise PermissionError(13, "Permission denied")

	monkeypatch.setattr(Path, "is_dir", denied)
	assert unusable_cwd(tmp_path) is None


_SHIM = "camas-shim"
_BATCH_NAME = _SHIM if sys.platform == "win32" else f"{_SHIM}.cmd"
"""The bare name that reaches a batch shim: Windows appends ``PATHEXT``, elsewhere only the literal
file name exists."""


def _batch_shim(directory: Path) -> Path:
	shim = directory / f"{_SHIM}.cmd"
	shim.write_bytes(b"@echo shim %*\r\n")
	shim.chmod(0o755)
	return shim


def _script_shim(directory: Path) -> Path:
	shim = directory / _SHIM
	shim.write_bytes(b'#!/bin/sh\necho shim "$@"\n')
	shim.chmod(0o755)
	return shim


def _launchable_shim(directory: Path) -> Path:
	"""A program named ``camas-shim`` that echoes its arguments — an npm-style ``.cmd`` shim on
	Windows, an executable script elsewhere."""
	return _batch_shim(directory) if sys.platform == "win32" else _script_shim(directory)


def test_resolve_program_finds_a_batch_shim_on_the_leaf_path_under_any_key_case(
	tmp_path: Path,
) -> None:
	shim = _batch_shim(tmp_path)
	program, *args = resolve_program((_BATCH_NAME, "hi"), {"Path": str(tmp_path)})
	assert Path(program) == shim
	assert args == ["hi"]


@pytest.mark.parametrize(
	"argv",
	[
		(),
		("definitely-not-a-camas-program",),
		(f"./{_SHIM}.cmd", "hi"),
		pytest.param(
			(f"dir\\{_SHIM}", "hi"),
			marks=pytest.mark.skipif(sys.platform != "win32", reason="a Windows path spelling"),
		),
		pytest.param(
			(f"C:{_SHIM}", "hi"),
			marks=pytest.mark.skipif(sys.platform != "win32", reason="a Windows path spelling"),
		),
	],
)
def test_resolve_program_passes_through_an_empty_argv_a_miss_and_a_name_with_a_directory(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, argv: tuple[str, ...]
) -> None:
	"""Each spelling would reach a shim the lookup can see from the cwd — so only the guard keeps it
	from being substituted."""
	_batch_shim(tmp_path)
	(tmp_path / "dir").mkdir()
	_batch_shim(tmp_path / "dir")
	monkeypatch.chdir(tmp_path)
	assert resolve_program(argv, {"PATH": str(tmp_path)}) == argv


def test_resolve_program_passes_through_an_env_without_path(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""Never the spawner's own ``PATH`` — the one ``shutil.which`` falls back to."""
	_batch_shim(tmp_path)
	monkeypatch.setenv("PATH", str(tmp_path))
	assert resolve_program((_BATCH_NAME, "hi"), {"OTHER": "x"}) == (_BATCH_NAME, "hi")


def test_resolve_program_leaves_a_program_that_is_not_a_batch_shim_to_process_creation(
	tmp_path: Path,
) -> None:
	"""An ``.exe`` (or, elsewhere, any executable) keeps process creation's own search order, which
	consults the system directories before ``PATH``."""
	program = tmp_path / ("camas-exe.exe" if sys.platform == "win32" else "camas-exe")
	program.write_bytes(b"")
	program.chmod(0o755)
	assert resolve_program(("camas-exe", "hi"), {"PATH": str(tmp_path)}) == ("camas-exe", "hi")


@pytest.mark.parametrize("program", [f"{_SHIM}.cmd.", f"{_SHIM}.cmd ", f"{_SHIM}.BAT. ."])
def test_resolve_program_refuses_a_batch_script_spelled_with_trailing_dots_or_spaces(
	program: str,
) -> None:
	"""Windows strips trailing dots and spaces from a file name, so these run the same script."""
	with pytest.raises(OSError, match=r"cmd\.exe metacharacter"):
		resolve_program((program, "a&whoami"), {})


@pytest.mark.parametrize("spelling", [f"{_SHIM}.cmd.", f"{_SHIM}.cmd ", f"{_SHIM}.cmd. ."])
def test_resolve_program_resolves_a_trailing_dot_or_space_spelling_to_the_same_shim(
	tmp_path: Path, spelling: str
) -> None:
	shim = _batch_shim(tmp_path)
	program, *args = resolve_program((spelling, "build"), {"PATH": str(tmp_path)})
	assert Path(program) == shim
	assert args == ["build"]


@pytest.mark.parametrize("arg", ["a&b", "x|y", "<in", "50%", "^", 'say "hi"', "two\nlines"])
def test_resolve_program_refuses_an_argument_cmd_exe_would_reparse(
	tmp_path: Path, arg: str
) -> None:
	_batch_shim(tmp_path)
	with pytest.raises(OSError, match=r"cmd\.exe metacharacter") as raised:
		resolve_program((_BATCH_NAME, "ok", arg), {"PATH": str(tmp_path)})
	assert raised.value.filename == arg


@pytest.mark.parametrize("program", [f"./{_SHIM}.cmd", f"tools/{_SHIM}.BAT", f"/abs/{_SHIM}.cmd"])
def test_resolve_program_refuses_for_a_batch_script_spelled_with_a_directory(program: str) -> None:
	"""cmd.exe re-parses a batch script's command line however the script was named."""
	with pytest.raises(OSError, match=r"cmd\.exe metacharacter") as raised:
		resolve_program((program, "a&whoami"), {})
	assert raised.value.filename == "a&whoami"


def test_resolve_program_refuses_a_shim_whose_own_path_holds_a_metacharacter(
	tmp_path: Path,
) -> None:
	directory = tmp_path / "R&D"
	directory.mkdir()
	shim = _batch_shim(directory)
	with pytest.raises(OSError, match=r"cmd\.exe metacharacter") as raised:
		resolve_program((_BATCH_NAME, "ok"), {"PATH": str(directory)})
	assert Path(raised.value.filename) == shim


def test_resolve_program_answers_an_absolute_shim_for_a_relative_path_entry(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""The child spawns in the leaf's own cwd, so the shim must not be named relative to camas's."""
	shim = _batch_shim(tmp_path)
	monkeypatch.chdir(tmp_path)
	program, *_ = resolve_program((_BATCH_NAME,), {"PATH": "."})
	assert Path(program).is_absolute()
	assert Path(program) == shim


def test_a_leaf_launches_a_program_found_only_on_its_own_path(tmp_path: Path) -> None:
	_launchable_shim(tmp_path)
	task = Task((_SHIM, "hello"), env={"PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"})
	completion = asyncio.run(run(task)).results[0].completion
	assert isinstance(completion, Finished)
	assert b"shim hello" in b"".join(completion.output)


def test_sequential_skip_nested_group() -> None:
	task = Sequential(
		Task(("python", "-c", "raise SystemExit(1)"), name="fail"),
		Parallel(
			Task(("python", "-c", "pass"), name="skipped1"),
			Task(("python", "-c", "pass"), name="skipped2"),
		),
	)
	result = asyncio.run(run(task))
	assert result.returncode == 1
	skips = {r.name: r.completion for r in result.results if r.name.startswith("skipped")}
	assert skips == {"skipped1": Skipped(1, "fail"), "skipped2": Skipped(1, "fail")}


def test_interactive_flag_gates_terminal_setup(monkeypatch: pytest.MonkeyPatch) -> None:
	calls: list[int] = []
	monkeypatch.setattr("camas.core.execution.suppress_ctrl_c_echo", lambda: calls.append(1))
	assert asyncio.run(run(Task(("python", "-c", "pass")), interactive=True)).returncode == 0
	assert asyncio.run(run(Task(("python", "-c", "pass")), interactive=False)).returncode == 0
	assert calls == [1]


@pytest.mark.parametrize(("interactive", "expected_stdin"), [(False, DEVNULL), (True, None)])
def test_leaf_stdin_follows_interactive(
	monkeypatch: pytest.MonkeyPatch, interactive: bool, expected_stdin: int | None
) -> None:
	captured: list[int | None] = []
	real = asyncio.create_subprocess_exec

	async def spy(*args: Any, **kwargs: Any) -> asyncio.subprocess.Process:
		captured.append(kwargs.get("stdin"))
		return await real(*args, **kwargs)

	monkeypatch.setattr(asyncio, "create_subprocess_exec", spy)
	assert asyncio.run(run(Task(("python", "-c", "pass")), interactive=interactive)).returncode == 0
	assert captured == [expected_stdin]


def test_matrix_nested_sequential_in_parallel() -> None:
	task = Parallel(
		Sequential(
			Task(("python", "-c", "pass"), name="a"), Task(("python", "-c", "pass"), name="b")
		),
		matrix={"X": ("1", "2")},
	)
	result = asyncio.run(run(task))
	assert result.returncode == 0
	assert len(result.results) == 4


def test_run_result_has_structured_results() -> None:
	task = Parallel(
		Task(("python", "-c", "pass"), name="a"),
		Task(("python", "-c", "raise SystemExit(1)"), name="b"),
	)
	result = asyncio.run(run(task))
	assert result.returncode == 1
	assert len(result.results) == 2
	assert result.elapsed > 0
	names = {r.name for r in result.results}
	assert names == {"a", "b"}


def test_spawn_cwd_resolves_relative_against_base(tmp_path: Path) -> None:
	assert spawn_cwd(tmp_path, Path("sub")) == tmp_path / "sub"


def _printed_cwd(result: RunResult) -> Path:
	completion = result.results[0].completion
	assert isinstance(completion, Finished)
	return Path(completion.output[0].decode().strip())


def test_run_resolves_relative_cwd_against_base(tmp_path: Path) -> None:
	(tmp_path / "sub").mkdir()
	task = Task(("python", "-c", "import os; print(os.getcwd())"), cwd=Path("sub"))
	result = asyncio.run(run(task, base=tmp_path))
	assert result.returncode == 0
	assert _printed_cwd(result).resolve() == (tmp_path / "sub").resolve()


def test_run_cwd_none_runs_in_base(tmp_path: Path) -> None:
	task = Task(("python", "-c", "import os; print(os.getcwd())"))
	result = asyncio.run(run(task, base=tmp_path))
	assert result.returncode == 0
	assert _printed_cwd(result).resolve() == tmp_path.resolve()


def test_run_base_none_preserves_process_cwd() -> None:
	task = Task(("python", "-c", "import os; print(os.getcwd())"))
	result = asyncio.run(run(task))
	assert result.returncode == 0
	assert _printed_cwd(result).resolve() == Path.cwd().resolve()


class RaisingProc(FakeChild):
	def __init__(self, error: type[Exception]) -> None:
		super().__init__()
		self.error = error

	def send_signal(self, sig: int, /) -> None:
		super().send_signal(sig)
		raise self.error


signalling_may_raise: Final = pytest.mark.parametrize(
	"error",
	[
		pytest.param(ProcessLookupError, id="child-gone"),
		pytest.param(ValueError, id="windows-rejects-sigint"),
	],
)


async def _forever() -> tuple[TaskResult, ...]:
	pending: asyncio.Future[tuple[TaskResult, ...]] = asyncio.get_running_loop().create_future()
	return await pending


def test_step_interrupt_forwards_twice_then_kills() -> None:
	a, b = Task("a"), Task("b")
	t0 = datetime(2026, 1, 1)
	p0, p1 = FakeChild(), FakeChild()
	procs: dict[int, Signalable] = {0: p0, 1: p1}
	interrupts = Interrupts(procs=procs)
	states: list[LeafState] = [Running(a, t0, b""), Running(b, t0, b"")]

	step_interrupt(interrupts, states)
	assert (p0.signals, p1.signals) == ([signal.SIGINT], [signal.SIGINT])
	assert states == [Interrupting(a, t0, b"", 1), Interrupting(b, t0, b"", 1)]

	step_interrupt(interrupts, states)
	assert p0.signals == [signal.SIGINT, signal.SIGINT]
	assert states == [Interrupting(a, t0, b"", 2), Interrupting(b, t0, b"", 2)]

	step_interrupt(interrupts, states)
	assert (p0.signals[2:], p1.signals[2:]) == ([KILL_SIGNAL], [KILL_SIGNAL])
	assert states == [
		Interrupting(a, t0, b"", KILL_PRESSES),
		Interrupting(b, t0, b"", KILL_PRESSES),
	]


@pytest.mark.parametrize(
	("count", "signals", "presses"),
	[
		(1, [signal.SIGINT], 1),
		(2, [signal.SIGINT, signal.SIGINT], 2),
		(4, [signal.SIGINT, signal.SIGINT, KILL_SIGNAL], KILL_PRESSES),
	],
)
def test_register_replays_the_missed_presses(count: int, signals: list[int], presses: int) -> None:
	"""A landed interrupt that missed registration replays the missed presses now — one
	SIGINT per press, a kill from the kill press on, and the leaf marked at the replayed
	count."""
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = FakeChild()
	interrupts = Interrupts(procs={}, count=count)
	states: list[LeafState] = [Running(a, t0, b"")]

	interrupts.register(states, 0, proc)
	assert interrupts.procs[0] is proc
	assert proc.signals == signals
	assert states == [Interrupting(a, t0, b"", presses)]


@pytest.mark.parametrize("returncode", list(SIGINT_DEATH_SIGNATURES))
def test_register_marks_interrupting_but_skips_signals_for_a_group_killed_child(
	returncode: int,
) -> None:
	"""A child the terminal's group SIGINT killed in the spawn window is already reaped with
	SIGINT's death signature; its signals are skipped, but the Interrupting attribution
	stands."""
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = FakeChild(returncode=returncode)
	interrupts = Interrupts(procs={}, count=1)
	states: list[LeafState] = [Running(a, t0, b"")]

	interrupts.register(states, 0, proc)
	assert proc.signals == []
	assert states == [Interrupting(a, t0, b"", 1)]


@pytest.mark.parametrize("returncode", [0, -signal.SIGSEGV, -signal.SIGABRT, -signal.SIGTERM])
def test_register_leaves_a_reaped_child_without_the_signature_to_its_own_attribution(
	returncode: int,
) -> None:
	"""A naturally-exited child, or a non-SIGINT signal death (a segfault, abort, external
	SIGTERM), keeps its own attribution: the replay neither signals nor marks it."""
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = FakeChild(returncode=returncode)
	interrupts = Interrupts(procs={}, count=1)
	states: list[LeafState] = [Running(a, t0, b"")]

	interrupts.register(states, 0, proc)
	assert proc.signals == []
	assert states == [Running(a, t0, b"")]


@signalling_may_raise
def test_register_suppresses_an_error_of_the_signal(error: type[Exception]) -> None:
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = RaisingProc(error)
	interrupts = Interrupts(procs={}, count=KILL_PRESSES)
	states: list[LeafState] = [Running(a, t0, b"")]

	interrupts.register(states, 0, proc)
	assert proc.signals == [signal.SIGINT, signal.SIGINT, KILL_SIGNAL]
	assert states == [Interrupting(a, t0, b"", KILL_PRESSES)]


def test_step_interrupt_skips_a_reaped_child() -> None:
	"""A reaped child is left to its own attribution — the press lands, but the child
	exited before it could be touched."""
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = FakeChild(returncode=0)
	interrupts = Interrupts(procs={0: proc}, count=0)
	states: list[LeafState] = [Running(a, t0, b"")]

	step_interrupt(interrupts, states)
	assert interrupts.count == 1
	assert proc.signals == []
	assert states == [Running(a, t0, b"")]


@pytest.mark.parametrize("returncode", list(SIGINT_DEATH_SIGNATURES))
def test_step_interrupt_marks_a_group_killed_reaped_child(returncode: int) -> None:
	"""A child the press's group SIGINT killed before the handler dispatched is reaped with
	SIGINT's death signature; it owns the mark without a signal attempt — the reaped state
	makes the attempt a production no-op, the same mark-only split register uses."""
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = FakeChild(returncode=returncode)
	interrupts = Interrupts(procs={0: proc}, count=0)
	states: list[LeafState] = [Running(a, t0, b"")]

	step_interrupt(interrupts, states)
	assert proc.signals == []
	assert states == [Interrupting(a, t0, b"", 1)]


@signalling_may_raise
def test_step_interrupt_escalates_past_the_errors_of_its_signals(error: type[Exception]) -> None:
	a = Task("a")
	t0 = datetime(2026, 1, 1)
	proc = RaisingProc(error)
	interrupts = Interrupts(procs={0: proc}, count=0)
	states: list[LeafState] = [Running(a, t0, b"")]

	for _ in range(KILL_PRESSES):
		step_interrupt(interrupts, states)
	assert interrupts.count == KILL_PRESSES
	assert proc.signals == [signal.SIGINT, signal.SIGINT, KILL_SIGNAL]
	assert states == [Interrupting(a, t0, b"", KILL_PRESSES)]


def test_fourth_press_cancels_run_and_await_run_returns_the_rebuild_sentinel() -> None:
	"""The press-4 cancel returns None — the caller's signal to rebuild the results from the
	states — rather than an empty tuple a completed run could also produce."""

	async def scenario() -> tuple[bool, tuple[TaskResult, ...] | None]:
		main = asyncio.ensure_future(_forever())
		await asyncio.sleep(0)
		procs: dict[int, Signalable] = {0: FakeChild()}
		interrupts = Interrupts(procs=procs, main_task=main)
		states: list[LeafState] = [Running(Task("x"), datetime(2026, 1, 1), b"")]
		for _ in range(4):
			step_interrupt(interrupts, states)
		results = await await_run(main, interrupts, states)
		return main.cancelled(), results

	cancelled, results = asyncio.run(scenario())
	assert cancelled is True
	assert results is None


def test_recovered_results_rebuilds_every_leaf_after_the_cancel() -> None:
	"""The 4th press cancels the task tree, so the results it can no longer return are
	rebuilt from the states: a completed leaf keeps its carried completion, a mid-flight leaf
	reads Stopped and receives the CompletedEvent its cancelled run_cmd never dispatched."""

	finished = Finished(0, 0.1, ())

	async def scenario() -> tuple[tuple[TaskResult, ...], list[TaskEvent]]:
		a, b, c, d, e = Task("a"), Task("b"), Task("c"), Task("d"), Task("e")
		events: list[TaskEvent] = []

		async def dispatch(leaf_idx: int, event: TaskEvent) -> None:
			events.append(event)

		states: list[LeafState] = [
			Completed(a, finished),
			Running(b, datetime(2026, 1, 1), b"out"),
			Interrupting(c, datetime(2026, 1, 1), b"out", 2),
			Interrupting(d, datetime(2026, 1, 1), b"out", KILL_PRESSES),
			Waiting(e),
		]
		ctx = RunContext(
			dispatch=dispatch,
			leaves=(a, b, c, d, e),
			index_map={id(t): i for i, t in enumerate((a, b, c, d, e))},
			limiter=nullcontext(),
			interrupts=Interrupts(procs={}),
			states=states,
			base=None,
			child_stdin=None,
			leaf_color=True,
			identities=None,
		)
		return await recovered_results(ctx, states), events

	results, events = asyncio.run(scenario())
	assert [r.name for r in results] == ["a", "b", "c", "d", "e"]
	assert results[0].completion is finished
	assert isinstance(results[1].completion, Stopped)
	assert results[1].completion.returncode == INTERRUPT_RC
	assert isinstance(results[2].completion, Stopped)
	assert results[2].completion.returncode == -signal.SIGINT
	assert isinstance(results[3].completion, Stopped)
	assert results[3].completion.returncode == KILL_DEATH_RC
	assert isinstance(results[4].completion, Stopped)
	assert results[4].completion.elapsed == 0.0
	assert [e.leaf_index for e in events] == [1, 2, 3, 4]
	assert all(isinstance(e, CompletedEvent) for e in events)


def test_cancelled_spawn_skips_the_kill_and_reap(monkeypatch: pytest.MonkeyPatch) -> None:
	"""A cancel landing while the child is still spawning has no proc to kill or reap — the
	handler and the finally both pass the ``None`` proc through and the cancellation
	propagates."""

	async def scenario() -> None:
		async def never_spawns(*args: object, **kwargs: object) -> asyncio.subprocess.Process:
			await asyncio.get_running_loop().create_future()
			raise AssertionError("the cancelled spawn never returns")

		monkeypatch.setattr(asyncio, "create_subprocess_exec", never_spawns)
		a = Task("a")

		async def dispatch(leaf_idx: int, event: TaskEvent) -> None:
			return None

		ctx = RunContext(
			dispatch=dispatch,
			leaves=(a,),
			index_map={id(a): 0},
			limiter=nullcontext(),
			interrupts=Interrupts(procs={}),
			states=[Waiting(a)],
			base=None,
			child_stdin=None,
			leaf_color=True,
			identities=None,
		)
		task = asyncio.ensure_future(run_cmd(a, 0, ctx))
		await asyncio.sleep(0)
		task.cancel()
		with pytest.raises(asyncio.CancelledError):
			await task

	asyncio.run(scenario())


@pytest.mark.parametrize("count", [0, 1, 2, KILL_PRESSES])
def test_await_run_re_raises_an_external_cancellation(count: int) -> None:
	"""A client cancelling the awaiting task — not the press-4 path, which passes
	KILL_PRESSES first — must not be swallowed: the tracked leaves are killed, the run is
	cancelled, and the cancellation re-raised, at every count on the boundary's client side."""

	async def scenario() -> tuple[bool, list[int]]:
		main = asyncio.ensure_future(_forever())
		proc = FakeChild()
		interrupts = Interrupts(procs={0: proc}, count=count, main_task=main)
		await_task = asyncio.ensure_future(await_run(main, interrupts, [Waiting(Task("a"))]))
		await asyncio.sleep(0)
		await_task.cancel()
		with pytest.raises(asyncio.CancelledError):
			await await_task
		return main.cancelled(), proc.signals

	cancelled, signals = asyncio.run(scenario())
	assert cancelled is True
	assert signals == [KILL_SIGNAL]


class _SignalAfterOutputs:
	"""Fire SIGINT ``presses`` times once ``count`` distinct leaves have emitted output — a
	deterministic replacement for a fixed wall-clock timer. A leaf's output arrives only after its
	subprocess is spawned *and* registered for interruption (its ``StartedEvent`` fires before the
	spawn), so a slow CI runner can't deliver the signal while a child is still unstarted and
	unkillable — the macOS-ARM SIGINT race fixed for a sibling test in #156/#161, applied here to
	the other two. All ``presses`` fire in one handler batch: CPython's self-pipe wakeup runs the
	``on_sigint`` callbacks back to back in a single loop iteration, so a press-4 cancel always
	lands before the watcher's reap callbacks can resume a leaf's ``run_cmd``."""

	def __init__(self, count: int, presses: int = 1) -> None:
		self.count = count
		self.presses = presses
		self.started: set[int] = set()

	async def setup(self, task: TaskNode) -> None:
		return None

	async def on_event(self, event: TaskEvent, states: Sequence[LeafState], ctx: None) -> None:
		if isinstance(event, OutputEvent) and len(self.started) < self.count:
			self.started.add(event.leaf_index)
			if len(self.started) == self.count:
				for _ in range(self.presses):
					os.kill(os.getpid(), signal.SIGINT)

	async def teardown(self, ctxs: tuple[None, ...]) -> None:
		return None


_PRINT_THEN_SLEEP: Final = "print('up', flush=True); import time; time.sleep(5)"
"""Emit a line (so an ``OutputEvent`` marks the subprocess registered), then sleep long enough to
be interrupted while running."""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handling only")
def test_ctrl_c_forwards_sigint_and_exits_130() -> None:
	async def scenario() -> RunResult:
		task = Parallel(
			Task(("python", "-c", _PRINT_THEN_SLEEP), name="a"),
			Task(("python", "-c", _PRINT_THEN_SLEEP), name="b"),
		)
		return await run(task, effects=(_SignalAfterOutputs(2),))

	result = asyncio.run(scenario())
	assert result.returncode == INTERRUPT_RC
	assert result.results
	assert all(isinstance(r.completion, Stopped) for r in result.results)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handling only")
def test_ctrl_c_resolves_jobs_queued_leaves_as_stopped() -> None:
	async def scenario() -> RunResult:
		task = Parallel(
			*(Task(("python", "-c", _PRINT_THEN_SLEEP), name=f"t{i}") for i in range(4))
		)
		return await run(task, jobs=1, effects=(_SignalAfterOutputs(1),))

	result = asyncio.run(scenario())
	assert result.returncode == INTERRUPT_RC
	assert len(result.results) == 4
	assert all(isinstance(r.completion, Stopped) for r in result.results)


_IGNORE_SIGINT_THEN_SLEEP: Final = (
	"import signal; signal.signal(signal.SIGINT, signal.SIG_IGN); "
	"print('up', flush=True); import time; time.sleep(60)"
)
"""Emit a line (registered), then ignore SIGINT so only the kill press can end the child —
the 4th press's cancel catches the tree while the children's reaps are still pending."""


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handling only")
def test_fourth_press_omits_no_leaf_from_the_results() -> None:
	"""#295: the 4th press cancels the task tree mid-flight; the results are rebuilt from the
	states so every leaf appears — the mid-flight ones Stopped, not silently omitted."""

	async def scenario() -> RunResult:
		task = Parallel(
			*(Task(("python", "-c", _IGNORE_SIGINT_THEN_SLEEP), name=f"t{i}") for i in range(3))
		)
		return await run(task, effects=(_SignalAfterOutputs(3, presses=4),))

	result = asyncio.run(scenario())
	assert result.returncode == INTERRUPT_RC
	assert result.interrupt_count == 4
	assert len(result.results) == 3
	assert all(isinstance(r.completion, Stopped) for r in result.results)
	assert all(r.completion.returncode == KILL_DEATH_RC for r in result.results)


class _SignalAfterStarted:
	"""Fire SIGINT once, when a leaf's first ``StartedEvent`` fires — inside ``run_cmd``'s window
	between the interrupt check and the subprocess registration, the gap #265 is about."""

	def __init__(self) -> None:
		self.fired = False

	async def setup(self, task: TaskNode) -> None:
		return None

	async def on_event(self, event: TaskEvent, states: Sequence[LeafState], ctx: None) -> None:
		if isinstance(event, StartedEvent) and not self.fired:
			self.fired = True
			os.kill(os.getpid(), signal.SIGINT)

	async def teardown(self, ctxs: tuple[None, ...]) -> None:
		return None


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handling only")
def test_ctrl_c_during_the_spawn_window_reaches_the_child() -> None:
	"""#265: an interrupt landing after ``run_cmd``'s early-out check but before the subprocess
	registers must still reach the child — the freshly spawned proc is brought in line at
	registration instead of running to completion uninterruptedly."""

	async def scenario() -> RunResult:
		task = Task(("python", "-c", "import time; time.sleep(5)"), name="slow")
		return await run(task, effects=(_SignalAfterStarted(),))

	result = asyncio.run(scenario())
	assert result.returncode == INTERRUPT_RC
	assert result.results
	stopped = result.results[0].completion
	assert isinstance(stopped, Stopped)
	assert stopped.returncode != 0


if sys.platform == "linux":  # pragma: no branch
	from ..children import exit_unseen_by_the_loop, exits_when_told

	@pytest.mark.parametrize("returncode", [0, 3])
	async def test_ctrl_c_keeps_the_exit_code_of_a_child_whose_exit_the_loop_had_not_seen(
		monkeypatch: pytest.MonkeyPatch, tmp_path: Path, returncode: int
	) -> None:
		from camas.core import execution as execution_module

		may_exit = tmp_path / "may_exit"
		original_spawn = execution_module._spawn_stage  # noqa: SLF001  # pyright: ignore[reportPrivateUsage]  # the monkeypatched seam, kept for pass-through

		async def spawn_then_exit(task: Task, ctx: RunContext, **kwargs: Any) -> Child:
			proc = await original_spawn(task, ctx, **kwargs)
			exit_unseen_by_the_loop(proc, may_exit)
			return proc

		monkeypatch.setattr(execution_module, "_spawn_stage", spawn_then_exit)
		result = await run(
			Task(exits_when_told(may_exit, returncode)), effects=(_SignalAfterStarted(),)
		)
		stopped = result.results[0].completion
		assert isinstance(stopped, Stopped)
		assert stopped.returncode == returncode


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handling only")
def test_ctrl_c_keeps_pre_interrupt_completion_finished() -> None:
	class _SignalAfterQuick:
		async def setup(self, task: TaskNode) -> None:
			return None

		async def on_event(self, event: TaskEvent, states: Sequence[LeafState], ctx: None) -> None:
			if isinstance(event, CompletedEvent) and event.task.name == "quick":
				os.kill(os.getpid(), signal.SIGINT)

		async def teardown(self, ctxs: tuple[None, ...]) -> None:
			pass

	async def scenario() -> RunResult:
		task = Parallel(
			Task(("python", "-c", "pass"), name="quick"),
			Task(("python", "-c", "import time; time.sleep(5)"), name="slow"),
		)
		return await run(task, effects=(_SignalAfterQuick(),))

	result = asyncio.run(scenario())
	by_name = {r.name: r.completion for r in result.results}
	assert isinstance(by_name["quick"], Finished)
	assert isinstance(by_name["slow"], Stopped)


class _FakeStdin:
	def __init__(self, fd: int) -> None:
		self._fd = fd

	def fileno(self) -> int:
		return self._fd


def test_suppress_and_restore_ctrl_c_echo(monkeypatch: pytest.MonkeyPatch) -> None:
	if sys.platform != "win32":  # pragma: no branch
		import termios

		master, slave = os.openpty()
		try:
			on = termios.tcgetattr(slave)
			on[3] |= termios.ECHOCTL
			termios.tcsetattr(slave, termios.TCSANOW, on)
			monkeypatch.setattr(sys, "stdin", _FakeStdin(slave))

			saved = suppress_ctrl_c_echo()
			assert saved is not None
			assert not termios.tcgetattr(slave)[3] & termios.ECHOCTL

			restore_tty(saved)
			assert termios.tcgetattr(slave)[3] & termios.ECHOCTL
		finally:
			os.close(master)
			os.close(slave)


async def test_run_stamps_each_result_with_its_carried_identity() -> None:
	"""The identity tuple is parallel to the leaves: index i's TaskResult carries identity i,
	regardless of what the leaf's command was rewritten to report."""

	tree = Parallel(
		Task("python -c 'print(1)'"),
		Task("python -c 'print(2)'", name="two"),
	)
	identities = (CacheKey("python -c 'print(1)'", 0), CacheKey("two", 0))
	result = await run(tree, identities=identities)
	assert tuple(r.identity for r in result.results) == identities


async def test_run_rejects_identities_not_parallel_to_the_leaves() -> None:
	"""The identities tuple is load-bearing: a mismatch is a clear error at the boundary, not an
	opaque IndexError halfway through the run."""

	tree = Parallel(Task("python -c 'pass'"), Task("python -c 'pass'", name="two"))
	with pytest.raises(ValueError, match="parallel"):
		await run(tree, identities=(CacheKey("only-one", 0),))


async def test_run_rejects_identities_with_non_cache_key_elements() -> None:
	"""A tuple of anything but CacheKeys — the trailing-comma slip ``CacheKey(...)`` alone, or
	a rewritten mapping's items — fails at the boundary instead of at teardown."""
	from typing import cast

	tree = Parallel(Task("python -c 'pass'"), Task("python -c 'pass'", name="two"))
	with pytest.raises(ValueError, match="must be a tuple of per-leaf cache keys"):
		await run(tree, identities=cast("tuple[CacheKey, ...]", (CacheKey("a", 0), "b")))


async def test_run_rejects_identities_that_are_not_a_tuple() -> None:
	"""A non-tuple identities value — a pre-#289-style label→key dict, whose length can even
	match the leaf count — fails loudly at the boundary instead of KeyErroring at indexing."""
	from typing import cast

	tree = Parallel(Task("python -c 'pass'"), Task("python -c 'pass'", name="two"))
	with pytest.raises(ValueError, match="must be a tuple"):
		await run(
			tree,
			identities=cast("tuple[CacheKey, ...]", {"a": CacheKey("a", 0), "b": CacheKey("b", 0)}),
		)


@pytest.mark.skipif(
	sys.platform == "win32", reason="the forked seam is the unix subprocess transport"
)
@pytest.mark.usefixtures("cancel_inside_spawn")
@pytest.mark.parametrize("interactive", [True, False])
async def test_a_cancel_inside_the_real_spawn_leaves_no_child(
	forked: list[subprocess.Popen[bytes]], interactive: bool
) -> None:
	"""asyncio's own transport kills and reaps a child whose spawn is cancelled, so a leaf at a
	terminal needs no shield around the spawn — pinned against the real spawn, not a fake
	suspension."""
	with pytest.raises(asyncio.CancelledError):
		await run(Task(("python", "-c", "import time; time.sleep(60)")), interactive=interactive)
	assert len(forked) == 1
	assert forked[0].returncode is not None


@pytest.mark.skipif(
	sys.platform == "win32", reason="the forked seam is the unix subprocess transport"
)
async def test_a_failing_effect_mid_stream_still_reaps_the_child(
	forked: list[subprocess.Popen[bytes]],
) -> None:
	"""Any failure that interrupts a leaf — not only a cancel — kills and reaps its child before
	propagating; an Effect raising on the leaf's output used to leave it running."""
	from typing import NamedTuple

	class Ctx(NamedTuple):
		pass

	class BoomError(Exception):
		pass

	class FailsOnOutput:
		async def setup(self, task: TaskNode) -> Ctx:
			return Ctx()

		async def on_event(self, event: TaskEvent, states: Sequence[LeafState], ctx: Ctx) -> Ctx:
			if isinstance(event, OutputEvent):
				raise BoomError
			return ctx

		async def teardown(self, ctxs: tuple[Ctx, ...]) -> None:
			pass

	leaf = Task(("python", "-c", "print('ready', flush=True); import time; time.sleep(60)"))
	try:
		with pytest.raises(BoomError):
			await run(leaf, effects=(FailsOnOutput(),), interactive=False)
		assert len(forked) == 1
		assert forked[0].returncode is not None
	finally:
		for child in forked:
			if child.poll() is None:  # pragma: no cover — only an orphaned child is still alive
				child.kill()
				child.wait()


async def test_a_command_that_is_too_long_says_so() -> None:
	result = await run(Task((sys.executable, "-c", "pass", "x" * 2_500_000)))
	completion = result.results[0].completion
	assert isinstance(completion, Errored)
	assert "the command is too long for this system (2,5" in completion.message


def test_windows_reports_a_command_that_is_too_long_as_a_missing_file() -> None:
	class TooLongError(FileNotFoundError):
		winerror = 206

	assert "too long" in start_error_message(TooLongError(2, "No such file"), ("ruff",), None)
	assert "no such file" in start_error_message(FileNotFoundError(2, "x"), ("ruff",), None)
