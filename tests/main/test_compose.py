# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

import pytest

from camas import Claude, Config, Parallel, Pipe, Project, Sequential, Task
from camas.core.scope import scope_to_changed
from camas.main.compose import load_py_tasks_state, load_scope, state_from_scope
from camas.main.state import LoadErr, LoadOk
from camas.v0.ref import Ref

if TYPE_CHECKING:
	from camas.v0.task import TaskNode


def _write(path: Path, content: str) -> Path:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(content, encoding="utf-8")
	return path


def _leaf(name: str, *, cwd: str | None = None, github: str | None = None) -> str:
	cwd_kw = f", cwd={cwd!r}" if cwd is not None else ""
	gh = f"{name}_gh = Task(('python', '-c', 'pass'), name='{name}-gh')\n" if github else ""
	gh_kw = f", github_task={name}_gh" if github else ""
	return (
		"from camas import Config, Task\n"
		f"{name} = Task(('python', '-c', 'pass'), name='{name}'{cwd_kw})\n"
		f"{gh}"
		f"_ = Config(default_task={name}{gh_kw})\n"
	)


def test_child_naming_warnings_surface_from_parent_root(tmp_path: Path) -> None:
	"""A child project's naming advisories (a redundant name=, an anonymous Config field) reach
	the parent's ``camas --check`` prefixed by the child's binding, so a monorepo checked from the
	root doesn't silently drop them."""
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project\nlibs = Project('libs')\n_ = Config(default_task=libs)\n",
	)
	_write(
		tmp_path / "libs" / "tasks.py",
		"from camas import Config, Sequential, Task\n"
		"fix = Sequential(Task('a'), name='fix')\n"
		"_ = Config(default_task=fix)\n",
	)
	warnings = load_scope(tmp_path / "tasks.py").naming_warnings
	assert any(w.startswith("libs: ") and "name='fix'" in w for w in warnings)


def test_project_mounts_child_namespace(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"libs = Project('libs')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert set(tasks) == {"root", "libs", "libs.build"}
	assert tasks["libs"].name == "libs.build"


def test_project_rebases_cwd_two_levels(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"libs = Project('libs')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(
		tmp_path / "libs" / "tasks.py",
		"from camas import Config, Project, Task\n"
		"build = Task(('python', '-c', 'pass'), name='build')\n"
		"search = Project('search')\n"
		"_ = Config(default_task=build)\n",
	)
	_write(tmp_path / "libs" / "search" / "tasks.py", _leaf("lint", cwd="src"))
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert tasks["libs.search.lint"].cwd == Path("libs/search/src")
	assert tasks["libs.search"].cwd == Path("libs/search/src")


def test_an_option_from_a_scope_function_stays_an_option_in_a_project(tmp_path: Path) -> None:
	_write(tmp_path / "tasks.py", "from camas import Project\napi = Project('api')\n")
	_write(
		tmp_path / "api" / "tasks.py",
		"from camas import Config, Task\n"
		"own = Task('echo {paths}', cwd='app', paths=lambda c: ('--only', *c))\n"
		"_ = Config(default_task=own)\n",
	)
	scoped = scope_to_changed(
		load_scope(tmp_path / "tasks.py").tasks["api.own"], ("api/app/c.py", "api/app/-d.py")
	)
	assert isinstance(scoped, Task)
	assert scoped.cmd == "echo --only c.py ./-d.py"


def test_a_when_function_is_not_asked_when_nothing_in_its_project_changed(tmp_path: Path) -> None:
	_write(tmp_path / "tasks.py", "from camas import Project\napi = Project('api')\n")
	_write(
		tmp_path / "api" / "tasks.py",
		"from camas import Config, Task\n"
		"own = Task('t', when=lambda c: not any(p.endswith('.md') for p in c))\n"
		"_ = Config(default_task=own)\n",
	)
	own = load_scope(tmp_path / "tasks.py").tasks["api.own"]
	assert scope_to_changed(own, ("docs/x.md",)) is None
	assert scope_to_changed(own, ("api/x.md", "docs/x.py")) is None
	assert scope_to_changed(own, ("api/b.py", "docs/x.md")) is own


def test_gap_dir_named_by_import(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"api = Project('services/api')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "services" / "api" / "tasks.py", _leaf("deploy"))
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert "api" in tasks
	assert tasks["api.deploy"].cwd == Path("services/api")


def test_config_default_task_binding_resolves_once(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Parallel, Project\n"
		"libs = Project('libs')\n"
		"both = Parallel(libs, name='both')\n"
		"_ = Config(default_task=both)\n",
	)
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	loaded = load_scope(tmp_path / "tasks.py")
	assert loaded.config is not None
	assert loaded.config.default_task == loaded.tasks["both"]
	assert loaded.tasks["both"].name == "both"


def test_github_task_composite_resolves(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Parallel, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"libs = Project('libs')\n"
		"_ = Config(default_task=root, github_task=Parallel(libs))\n",
	)
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	config = load_scope(tmp_path / "tasks.py").config
	assert config is not None
	assert isinstance(config.github_task, Parallel)
	(child,) = config.github_task.tasks
	assert child.name == "libs.build"


def test_inline_project_namespaces_by_basename_without_mounting(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Parallel, Project\n"
		"_ = Config(default_task=Parallel(Project('libs'), name='all'))\n",
	)
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	loaded = load_scope(tmp_path / "tasks.py")
	assert loaded.config is not None
	assert isinstance(loaded.config.default_task, Parallel)
	(child,) = loaded.config.default_task.tasks
	assert child.name == "libs.build"
	assert not any(key.endswith(".build") for key in loaded.tasks)


def test_context_github_selects_github_task(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("GITHUB_ACTIONS", "true")
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"web = Project('web')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "web" / "tasks.py", _leaf("build", github="ship"))
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert tasks["web"].name == "web.build-gh"


def test_context_agent_selects_run_default(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CAMAS_AGENT", "1")
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	_write(
		tmp_path / "tasks.py",
		"from camas import Claude, Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"child = Project('child')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(
		tmp_path / "child" / "tasks.py",
		"from camas import Claude, Config, Task\n"
		"work = Task(('python', '-c', 'pass'), name='work')\n"
		"agent_default = Task(('python', '-c', 'pass'), name='agent-default')\n"
		"_ = Config(default_task=work, agent=Claude(fix=work, default=agent_default))\n",
	)
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert tasks["child"].name == "child.agent-default"


def test_config_agent_fields_resolved(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Claude, Config, Project\n"
		"child = Project('child')\n"
		"_ = Config(default_task=child, agent=Claude(fix=child))\n",
	)
	_write(
		tmp_path / "child" / "tasks.py",
		"from camas import Claude, Config, Task\n"
		"build = Task(('python', '-c', 'pass'), name='build')\n"
		"fixer = Task(('python', '-c', 'pass'), name='fixer')\n"
		"_ = Config(default_task=build, agent=Claude(fix=fixer))\n",
	)
	config = load_scope(tmp_path / "tasks.py").config
	assert config is not None
	assert config.agent is not None
	assert config.agent.fix.name == "child.fixer"


def test_each_field_composes_the_childs_matching_field(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	_write(
		tmp_path / "tasks.py",
		"from camas import Claude, Config, Parallel, Project\n"
		"child = Project('child')\n"
		"_ = Config(\n"
		"    default_task=Parallel(child),\n"
		"    github_task=Parallel(child),\n"
		"    agent=Claude(fix=Parallel(child), check=Parallel(child)),\n"
		")\n",
	)
	_write(
		tmp_path / "child" / "tasks.py",
		"from camas import Claude, Config, Task\n"
		"default = Task(('python', '-c', 'pass'), name='c-default')\n"
		"github = Task(('python', '-c', 'pass'), name='c-github')\n"
		"fixer = Task(('python', '-c', 'pass'), name='c-fix')\n"
		"checker = Task(('python', '-c', 'pass'), name='c-check')\n"
		"_ = Config(\n"
		"    default_task=default,\n"
		"    github_task=github,\n"
		"    agent=Claude(fix=fixer, check=checker),\n"
		")\n",
	)
	config = load_scope(tmp_path / "tasks.py").config
	assert config is not None
	assert config.agent is not None
	assert isinstance(config.default_task, Parallel)
	assert isinstance(config.github_task, Parallel)
	assert isinstance(config.agent.fix, Parallel)
	assert isinstance(config.agent.check, Parallel)
	assert config.default_task.tasks[0].name == "child.c-default"
	assert config.github_task.tasks[0].name == "child.c-github"
	assert config.agent.fix.tasks[0].name == "child.c-fix"
	assert config.agent.check.tasks[0].name == "child.c-check"


def test_field_slot_is_independent_of_ambient_context(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Parallel, Project\n"
		"web = Project('web')\n"
		"_ = Config(github_task=Parallel(web))\n",
	)
	_write(tmp_path / "web" / "tasks.py", _leaf("build", github="ship"))
	config = load_scope(tmp_path / "tasks.py").config
	assert config is not None
	assert isinstance(config.github_task, Parallel)
	assert config.github_task.tasks[0].name == "web.build-gh"


def test_composing_a_missing_child_fix_is_attributed_to_child(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Claude, Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"child = Project('child')\n"
		"_ = Config(default_task=root, agent=Claude(fix=child))\n",
	)
	_write(tmp_path / "child" / "tasks.py", _leaf("build"))
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "child" / "tasks.py"
	assert "defines no fix task" in str(state.exception)


def test_agent_default_composes_each_child_run_default(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	_write(
		tmp_path / "tasks.py",
		"from camas import Claude, Config, Parallel, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"child = Project('child')\n"
		"_ = Config(default_task=root, agent=Claude(fix=root, default=Parallel(child)))\n",
	)
	_write(
		tmp_path / "child" / "tasks.py",
		"from camas import Claude, Config, Task\n"
		"work = Task(('python', '-c', 'pass'), name='work')\n"
		"agent_default = Task(('python', '-c', 'pass'), name='agent-default')\n"
		"_ = Config(default_task=work, agent=Claude(fix=work, default=agent_default))\n",
	)
	config = load_scope(tmp_path / "tasks.py").config
	assert config is not None
	assert config.agent is not None
	assert isinstance(config.agent.default, Parallel)
	assert config.agent.default.tasks[0].name == "child.agent-default"


def test_duplicate_project_reference_shares_load(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"a = Project('libs')\n"
		"b = Project('libs')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	tasks = load_scope(tmp_path / "tasks.py").tasks
	assert "a.build" in tasks
	assert "b.build" in tasks


def test_missing_project_target_raises(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"gone = Project('nope')\n"
		"_ = Config(default_task=root)\n",
	)
	with pytest.raises(ValueError, match="no tasks"):
		load_scope(tmp_path / "tasks.py")


def test_project_escaping_root_raises(tmp_path: Path) -> None:
	_write(
		tmp_path / "root" / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"up = Project('..')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "tasks.py", _leaf("outside"))
	with pytest.raises(ValueError, match="escapes the project root"):
		load_scope(tmp_path / "root" / "tasks.py")


def test_self_reference_is_a_cycle(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"loop = Project('.')\n"
		"_ = Config(default_task=root)\n",
	)
	with pytest.raises(ValueError, match="circular Project reference"):
		load_scope(tmp_path / "tasks.py")


def test_project_without_default_is_attributed_to_child(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"empty = Project('child')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "child" / "tasks.py", "from camas import Task\nx = Task('true', name='x')\n")
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "child" / "tasks.py"
	assert "defines no default task" in str(state.exception)


def test_broken_child_attributed_to_child(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"broken = Project('broken')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(tmp_path / "broken" / "tasks.py", "raise RuntimeError('boom')\n")
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "broken" / "tasks.py"
	assert "boom" in str(state.exception)


def test_broken_grandchild_attributed_to_grandchild(tmp_path: Path) -> None:
	_write(
		tmp_path / "tasks.py",
		"from camas import Config, Project, Task\n"
		"root = Task(('python', '-c', 'pass'), name='root')\n"
		"mid = Project('mid')\n"
		"_ = Config(default_task=root)\n",
	)
	_write(
		tmp_path / "mid" / "tasks.py",
		"from camas import Config, Project, Task\n"
		"m = Task(('python', '-c', 'pass'), name='m')\n"
		"deep = Project('deep')\n"
		"_ = Config(default_task=m)\n",
	)
	_write(tmp_path / "mid" / "deep" / "tasks.py", "raise RuntimeError('deep boom')\n")
	state = load_py_tasks_state(tmp_path / "tasks.py")
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "mid" / "deep" / "tasks.py"
	assert "deep boom" in str(state.exception)


def test_top_file_error_is_attributed_to_itself(tmp_path: Path) -> None:
	tasks_py = _write(tmp_path / "tasks.py", "raise RuntimeError('top boom')\n")
	state = load_py_tasks_state(tasks_py)
	assert isinstance(state, LoadErr)
	assert state.source == tasks_py
	assert "top boom" in str(state.exception)


def test_load_py_state_ok(tmp_path: Path) -> None:
	tasks_py = _write(tmp_path / "tasks.py", _leaf("build"))
	state = load_py_tasks_state(tasks_py)
	assert isinstance(state, LoadOk)
	assert "build" in state.tasks


def test_reserved_name_rejected(tmp_path: Path) -> None:
	tasks_py = _write(
		tmp_path / "tasks.py",
		"from camas import Task\nmcp = Task(('python', '-c', 'pass'), name='mcp')\n",
	)
	with pytest.raises(ValueError, match="reserved"):
		load_scope(tasks_py)


def test_state_from_scope_keeps_every_config_field() -> None:
	"""The load rebuilds the Config to resolve its task references — every other field must
	survive it, or a setting like ``leaf_color=False`` is silently reset to its default (#337)."""
	build = Task("true")
	config = Config(
		default_task=build,
		github_task=build,
		default_effects=(),
		default_github_effects=(),
		camas_dir=".custom-camas",
		agent=Claude(fix=build, check=build, default=build),
		leaf_color=False,
	)
	assert all(getattr(config, field) != getattr(Config(), field) for field in Config._fields)
	assert config.agent is not None
	assert all(getattr(config.agent, field) is not None for field in Claude._fields)
	state = state_from_scope({"build": build, "_": config})
	assert isinstance(state, LoadOk)
	assert state.config is not None
	assert (
		state.config._replace(
			default_task=config.default_task, github_task=config.github_task, agent=config.agent
		)
		== config
	)


def test_the_loaders_handle_every_task_valued_config_field() -> None:
	"""``resolve_config``, ``name_scope_config`` and ``anonymous_config_field_warnings`` each list
	the task-valued fields by hand; a new field whose annotation names a task type fails here
	until all three handle it."""
	from inspect import get_annotations

	def task_valued(record: type) -> frozenset[str]:
		return frozenset(
			field
			for field, hint in get_annotations(record).items()
			if any(
				kind in str(hint) for kind in ("Task", "Nodes", "Sequential", "Parallel", "Pipe")
			)
		)

	assert task_valued(Config) == {"default_task", "github_task"}
	assert task_valued(Claude) == {"fix", "check", "default"}


def test_state_from_scope_no_file_names_plain_bindings() -> None:
	state = state_from_scope({"build": Task("true", name="build")})
	assert isinstance(state, LoadOk)
	assert "build" in state.tasks
	assert state.source is None


def test_state_from_scope_no_file_with_project_errors() -> None:
	state = state_from_scope({"libs": Project("libs")})
	assert isinstance(state, LoadErr)
	assert "file-backed" in str(state.exception)


UNRESOLVED_REF = cast("TaskNode", Ref("b"))


@pytest.mark.parametrize(
	("config", "message"),
	[
		(
			Config(default_task=Pipe(Task("a"), UNRESOLVED_REF)),
			"Pipe stages must be Tasks — a nested group would mean several commands sharing one "
			"stream (in the Config's default task)",
		),
		(
			Config(github_task=Sequential(Task("a"), UNRESOLVED_REF)),
			"an unresolved Ref: task references must be resolved before a run (in the Config's "
			"github task)",
		),
		(
			Config(default_task=UNRESOLVED_REF),
			"an unresolved Ref: task references must be resolved before a run (in the Config's "
			"default task)",
		),
	],
	ids=("in-a-pipe", "in-a-group", "bare"),
)
def test_a_ref_reachable_only_through_config_is_rejected_at_load(
	config: Config, message: str
) -> None:
	"""A hand-written Ref the binding walk never sees, because it lives only in a Config field,
	fails the load with the boundary's message instead of a resolver's ``assert_never`` (#316)."""
	state = state_from_scope({"_": config})
	assert isinstance(state, LoadErr)
	assert str(state.exception) == message


def test_state_from_scope_with_file_composes(tmp_path: Path) -> None:
	_write(tmp_path / "libs" / "tasks.py", _leaf("build"))
	state = state_from_scope({"__file__": str(tmp_path / "tasks.py"), "libs": Project("libs")})
	assert isinstance(state, LoadOk)
	assert "libs.build" in state.tasks


def test_state_from_scope_broken_child_attributed(tmp_path: Path) -> None:
	_write(tmp_path / "broken" / "tasks.py", "raise RuntimeError('scope boom')\n")
	state = state_from_scope({"__file__": str(tmp_path / "tasks.py"), "broken": Project("broken")})
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "broken" / "tasks.py"
	assert "scope boom" in str(state.exception)


def test_state_from_scope_reserved_name_attributed_to_source(tmp_path: Path) -> None:
	state = state_from_scope(
		{"__file__": str(tmp_path / "tasks.py"), "mcp": Task("true", name="mcp")}
	)
	assert isinstance(state, LoadErr)
	assert state.source == tmp_path / "tasks.py"
	assert "reserved" in str(state.exception)
