# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import io
import json
import os
import threading
import time
from typing import TYPE_CHECKING

import pytest

from camas.core.hook_event import (
	SETTLED_MARKER_PREFIX,
	STALE_TEMP_MAX_AGE_S,
	HookEvent,
	await_settled,
	event_from_stdin,
	record_settled,
	record_settling,
	settled_marker,
)

if TYPE_CHECKING:
	from pathlib import Path

STOP = HookEvent(changed=None, session_id="s-1", prompt_id="p-1", stop_hook_active=False)


@pytest.fixture(autouse=True)
def markers_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	monkeypatch.setattr("camas.core.hook_event.tempfile.gettempdir", lambda: str(tmp_path))
	return tmp_path


def test_record_settled_marks_a_stop_events_prompt() -> None:
	record_settled(STOP)
	assert settled_marker("s-1").read_text(encoding="utf-8") == "p-1"


@pytest.mark.parametrize(
	"event",
	[
		STOP._replace(changed=("a.py",)),
		STOP._replace(session_id=None),
		STOP._replace(prompt_id=""),
	],
)
def test_record_settled_ignores_a_tool_batch_and_an_event_without_ids(
	markers_in: Path, event: HookEvent
) -> None:
	record_settling(event)
	record_settled(event)
	assert list(markers_in.iterdir()) == []


def test_record_settling_marks_a_stop_events_prompt_as_running() -> None:
	record_settling(STOP)
	assert settled_marker("s-1").read_text(encoding="utf-8") == "p-1 settling"


def test_await_settled_waits_past_the_start_window_while_the_fix_is_settling() -> None:
	record_settling(STOP)
	threading.Timer(0.2, record_settled, (STOP,)).start()
	assert await_settled(STOP, start=0.05, timeout=5.0, poll=0.01)


def test_await_settled_gives_up_on_a_settling_fix_at_the_deadline() -> None:
	record_settling(STOP)
	assert not await_settled(STOP, start=0.0, timeout=0.05, poll=0.01)


def test_await_settled_returns_once_its_prompt_is_marked() -> None:
	record_settled(STOP)
	assert await_settled(STOP, timeout=0.0)


def test_await_settled_gives_up_on_another_prompts_marker_at_the_deadline() -> None:
	record_settled(STOP._replace(prompt_id="p-0"))
	assert not await_settled(STOP, start=0.05, poll=0.01)


def test_await_settled_gives_up_without_a_marker_at_the_deadline() -> None:
	assert not await_settled(STOP, start=0.05, poll=0.01)


def test_await_settled_does_not_wait_on_an_event_without_ids() -> None:
	assert await_settled(STOP._replace(session_id=None), timeout=60.0)


def test_await_settled_polls_past_an_undecodable_marker() -> None:
	settled_marker("s-1").write_bytes(b"\xff\xfe")
	assert not await_settled(STOP, start=0.05, poll=0.01)


def test_record_settled_sweeps_only_stale_markers(markers_in: Path) -> None:
	stale = markers_in / f"{SETTLED_MARKER_PREFIX}stale"
	fresh = markers_in / f"{SETTLED_MARKER_PREFIX}fresh"
	stale.write_text("p-old")
	fresh.write_text("p-new")
	old = time.time() - STALE_TEMP_MAX_AGE_S - 60
	os.utime(stale, (old, old))
	record_settled(STOP)
	assert not stale.exists()
	assert fresh.exists()


def test_await_settled_reads_a_marker_caught_mid_write_as_settling() -> None:
	"""``write_text`` truncates before it writes; the empty file in between is never "no fix"."""
	settled_marker("s-1").write_text("")
	threading.Timer(0.2, record_settled, (STOP,)).start()
	assert await_settled(STOP, start=0.05, timeout=5.0, poll=0.01)


def _parsed(event: object, monkeypatch: pytest.MonkeyPatch) -> HookEvent:
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	return event_from_stdin()


def test_event_from_stdin_reads_the_cwd_and_the_running_subagents(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	event = _parsed(
		{
			"cwd": "/repo",
			"background_tasks": [
				{"id": "a1", "type": "subagent", "status": "running", "agent_type": "worker"},
				{"id": "a2", "type": "subagent", "status": "completed"},
				{"id": "b1", "type": "shell", "status": "running"},
				{"id": "a3", "type": "subagent", "status": "running"},
			],
		},
		monkeypatch,
	)
	assert event.cwd == "/repo"
	assert event.running_subagents == ("a1", "a3")


@pytest.mark.parametrize(
	"event",
	[
		[],
		{},
		{"cwd": 1, "background_tasks": None},
		{"background_tasks": {"id": "a1", "type": "subagent", "status": "running"}},
		{"background_tasks": ["a1", None, {}, {"type": "subagent", "status": "running"}]},
		{"background_tasks": [{"id": 1, "type": "subagent", "status": "running"}]},
		{"background_tasks": [{"id": "", "type": "subagent", "status": "running"}]},
		{"background_tasks": [{"id": "a1", "type": ["subagent"], "status": None}]},
	],
)
def test_event_from_stdin_tolerates_malformed_background_tasks(
	event: object, monkeypatch: pytest.MonkeyPatch
) -> None:
	parsed = _parsed(event, monkeypatch)
	assert (parsed.cwd, parsed.running_subagents) == (None, ())
