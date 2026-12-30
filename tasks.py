"""camas task definitions for this project."""

from pathlib import Path

from camas import Claude, Command, Config, Param, Sequential, Task, by_suffix

python = by_suffix((".py", ".pyi"))
python_and_config = by_suffix((".py", ".pyi", "pyproject.toml"))
format = Task("uv run ruff format {paths}", mutates=True, paths=python)
format_check = Task("uv run ruff format --check {paths}", paths=python)
lint = Task("uv run ruff check {paths}", paths=python_and_config)
lint_fix = Task("uv run ruff check --fix {paths}", mutates=True, paths=python_and_config)
readme_inputs = ("docs", "src/camas", "tests/fixtures", "pyproject.toml", "README.md")
readme = Task("uv run python -m docs.readme", mutates=True, when=readme_inputs)
readme_check = Task("uv run python -m docs.readme --check", when=readme_inputs)
readme_test = Task("uv run pytest --markdown-docs docs/README.in.md", when=readme_inputs)
fix = lint_fix + format + readme
actionlint = Task("uv run actionlint")
mypy = Task("uv run mypy .")
ty = Task("uv run ty check")
zuban = Task("uv run zuban check src tests docs --exclude tests.fixtures")
pyrefly = Task("uv run pyrefly check")
pyright = Task("uv run pyright src tests docs")

typecheck = mypy | pyright | ty | zuban | pyrefly
test = Task("uv run pytest --doctest-modules -v -m 'not slow'")
coverage = Task(
	"uv run pytest --doctest-modules -m 'not slow' --cov --cov-report=term-missing --cov-report=xml"
)
test_fast_core = Task("uv run pytest -m fast tests/core tests/effect")
test_fast_main = Task("uv run pytest -m fast tests/main --ignore=tests/main/test_config_names.py")
test_fast_doctest = Task(
	"uv run pytest --doctest-modules src/camas/core src/camas/effect src/camas/main src/camas/v0"
)
test_fast = test_fast_core | test_fast_main | test_fast_doctest

nix = Task("nix flake check --all-systems --print-build-logs")

release = Command(
	"uv run .github/scripts/release.py {version}",
	"git push origin main {version}",
	params={"version": Param(str, help="the release version, digits and dots")},
	help="assert clean synced main, bump VERSION, commit, tag, and push release",
)

all = Sequential(fix, actionlint | typecheck | coverage | readme_test)
check = format_check | lint | actionlint | typecheck | test | readme_check | readme_test
gate = (check - test) | test_fast | coverage

matrix = Sequential(
	Task("uv sync"),
	check,
	env={"UV_PROJECT_ENVIRONMENT": ".camas/.venv-{PY}", "UV_PYTHON": "{PY}"},
	matrix={
		"PY": tuple(
			stripped
			for line in (Path(__file__).parent / ".python-version").read_text().splitlines()
			if (stripped := line.strip()) and not stripped.startswith("#")
		)
	},
)

_ = Config(default_task=all, github_task=check, agent=Claude(fix=fix, check=gate))
