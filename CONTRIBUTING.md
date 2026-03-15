# Contributing to goop-face

Thank you for your interest in contributing to goop-face.

## Code of Conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). By participating, you agree to uphold it.

## Reporting Bugs

Use the [bug report template](https://github.com/kobepaw/goop-face/issues/new?template=bug_report.yml).

## Suggesting Features

Use the [feature request template](https://github.com/kobepaw/goop-face/issues/new?template=feature_request.yml).

## Development Setup

```bash
git clone https://github.com/kobepaw/goop-face.git
cd goop-face
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,mcp]"
```

## Running Tests

```bash
pytest                                        # all CPU tests
pytest -m "not gpu and not integration"       # unit tests only
pytest -m integration                         # requires running backend
```

## Code Quality

```bash
ruff check src/ tests/                        # lint
ruff format --check src/ tests/               # format check
mypy src/                                     # type check
```

## Pull Request Process

1. Fork and create a branch from `master`
2. Make your changes (one logical change per PR)
3. Add or update tests as needed
4. Ensure CI passes (lint, tests, type check)
5. Update CHANGELOG.md under `[Unreleased]`
6. Submit the PR using the PR template

## Commit Messages

Use conventional commits:
- `feat:` new feature
- `fix:` bug fix
- `docs:` documentation
- `ci:` CI/CD changes
- `refactor:` code refactoring
- `test:` test changes

## Reporting Issues

Open an issue at https://github.com/kobepaw/goop-face/issues with:
- What you expected vs. what happened
- Steps to reproduce
- Python version and OS

## License

By contributing, you agree that your contributions will be licensed under the Apache-2.0 License.
