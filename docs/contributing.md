# Contributing to PathoAI

This guide describes how to set up a development environment, run the configured formatting and analysis tools, and submit changes to PathoAI.

## Getting Started

1. Fork the repository on GitHub and clone your fork:

```bash
git clone https://github.com/Woffluon/PathoAI.git
cd PathoAI
```

2. Create a branch for your changes:

```bash
git checkout -b feature/your-feature-name
```

3. Create a Python 3.10+ virtual environment and install both runtime and development dependencies:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -r requirements/development.txt
```

`requirements/development.txt` uses `-c base.txt` only as a constraint file, so installing it alone does not install the runtime packages.

See the [Quickstart Guide](quickstart.md) for model file requirements and environment configuration, and [Dependencies](dependencies.md) for the full package list.

## Development Tools and Code Style

Tool versions are pinned in [requirements/development.in](../requirements/development.in) and [requirements/development.txt](../requirements/development.txt), and tool configuration lives in [pyproject.toml](../pyproject.toml).

### Formatting (`black` and `isort`)

`pyproject.toml` configures Black with `line-length = 100` and `target-version = ['py310']`, and isort with `profile = "black"`, `line_length = 100`, and `skip_gitignore = true`.

Format or check formatting before committing:

```bash
black .
isort .

# Check without modifying files
black --check .
isort --check-only .
```

### Linting and Static Analysis (`flake8`, `mypy`, `pylint`)

`pyproject.toml` configures mypy with `python_version = "3.10"`, `warn_return_any = true`, `warn_unused_configs = true`, `disallow_untyped_defs = false`, and `ignore_missing_imports = true`. There are no separate `.flake8` or `.pylintrc` files in the repository, so pass `--max-line-length=100` to `flake8` to match Black.

```bash
flake8 --max-line-length=100 .
mypy app.py config core outputs ui utils
pylint app.py config core outputs ui utils
```

Add type hints to new or modified function signatures and docstrings to public modules, classes, and functions.

### Dependency Management and Auditing (`pip-tools` and `pip-audit`)

If you modify `requirements/base.in` or `requirements/development.in`, recompile the lockfiles and scan for known vulnerabilities:

```bash
pip-compile requirements/base.in --output-file requirements/base.txt
pip-compile requirements/development.in --output-file requirements/development.txt
pip-audit -r requirements.txt
```

### Pre-commit Hooks

`pre-commit` is listed in `requirements/development.in`, but there is currently no `.pre-commit-config.yaml` file in the repository. Run the formatters and linters manually unless a `.pre-commit-config.yaml` is added.

## Testing Status

The repository does not currently contain a `tests/` directory, and `pytest` is not included in `requirements/development.in` or `requirements/development.txt`. Automated test commands such as `pytest tests/` will fail until a test suite is added.

When submitting code changes:

- Verify the application manually by running `streamlit run app.py` and exercising the affected workflow.
- Run `black --check .`, `isort --check-only .`, `flake8 --max-line-length=100 .`, and `mypy` on modified modules.
- If your PR introduces automated tests, document how to run them and add the test runner to `requirements/development.in` if needed.

## Documentation

When changing configuration, dependencies, or public APIs:

- Update docstrings in the modified Python modules.
- Update the relevant Markdown files under `docs/` (note that there is currently no `CHANGELOG.md` file or Sphinx `conf.py` in the repository).

## Commit Messages

Use short, descriptive commit messages. Conventional prefixes used in the project:

```text
feat: Add batch processing support
fix: Resolve memory leak in session cleanup
docs: Update installation instructions
refactor: Simplify image preprocessing pipeline
chore: Update pinned development dependencies
```

## Pull Request Process

1. Update code, docstrings, and relevant documentation under `docs/`.
2. Run formatting, linting, and type checks locally, and verify the affected behavior in `streamlit run app.py`.
3. Push your branch and open a pull request on GitHub against the default branch.
4. Keep the PR description focused on what changed, why, and how you verified it.

## Reporting Bugs and Requesting Features

Before opening an issue, check [GitHub Issues](https://github.com/Woffluon/PathoAI/issues).

For bug reports, include:

- Steps to reproduce the issue
- Expected behavior and actual behavior
- OS, Python version, and relevant package versions
- Error messages, tracebacks, or log entries from `app.log` / `error.log`

For feature requests, describe the use case, expected behavior, and any compatibility or memory constraints.

## Code of Conduct

Keep discussions respectful, constructive, and focused on the technical details of the code and documentation.

## License

By contributing to PathoAI, you agree that your contributions will be licensed under the GNU Affero General Public License v3.0 (AGPL-3.0). See [License](license.md) for details.
