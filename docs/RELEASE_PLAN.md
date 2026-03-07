# goop-face Open Source Release Plan

Status: Ready to execute. All items below are ordered by dependency.

---

## Phase 1: Community Files and Metadata (~2 hours)

All work happens in `~/code/goop-face`. Activate venv first:

```bash
cd ~/code/goop-face
source .venv/bin/activate
git checkout -b release/v0.1.0
```

### 1.1 Fix pyproject.toml metadata

Add these sections/changes to `pyproject.toml`:

**Add `[project.urls]` after the `license` line:**
```toml
[project.urls]
Homepage = "https://github.com/kobepaw/goop-face"
Repository = "https://github.com/kobepaw/goop-face"
Issues = "https://github.com/kobepaw/goop-face/issues"
Changelog = "https://github.com/kobepaw/goop-face/blob/master/CHANGELOG.md"
```

**Add `keywords` to `[project]`:**
```toml
keywords = ["face", "privacy", "facial-recognition", "adversarial", "protection", "mcp", "onnx"]
```

**Add Python 3.13 classifier** (CI already tests it):
```
"Programming Language :: Python :: 3.13",
```

**Add additional classifiers:**
```
"Topic :: Scientific/Engineering :: Artificial Intelligence",
"Operating System :: OS Independent",
```

### 1.2 Create SECURITY.md

```markdown
# Security Policy

## Supported Versions

| Version | Supported          |
|---------|--------------------|
| 0.1.x   | Yes                |

## Reporting a Vulnerability

**Do not file public GitHub issues for security vulnerabilities.**

Email: kobepaw@proton.me

- We will acknowledge your report within 48 hours
- We will provide a fix timeline within 7 days
- We follow coordinated disclosure with a 90-day window

## Scope

- goop-face client library, CLI, and MCP server
- Local ONNX inference pipeline
- Face detection integration

Out of scope:
- goop-face-engine (separate project)
- InsightFace upstream vulnerabilities (report to their maintainers)
```

### 1.3 Create CHANGELOG.md

```markdown
# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-03-06

### Added
- Local face detection using InsightFace buffalo_sc model
- Local CPU protection via ONNX perturbation generator (~30-60ms inference)
- GPU backend client (sync and async) for goop-face-engine
- MCP server with 4 tools: protect_face, detect_faces, analyze_face, batch_protect
- CLI with detect, protect, and analyze commands
- Protection modes: stealth (0.5x), balanced (0.8x), maximum (1.0x)
- INT8 quantized model support for faster local inference
- Batch processing support
- Quality validation via SSIM
- Example scripts (protect_photo.py, batch_protect.py)

[Unreleased]: https://github.com/kobepaw/goop-face/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/kobepaw/goop-face/releases/tag/v0.1.0
```

### 1.4 Create CODE_OF_CONDUCT.md

Use Contributor Covenant v2.1 (standard). Download from:
```bash
curl -o CODE_OF_CONDUCT.md https://www.contributor-covenant.org/version/2/1/code_of_conduct/code_of_conduct.md
```
Set the enforcement contact to `kobepaw@proton.me`.

### 1.5 Create CONTRIBUTING.md

```markdown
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
pytest                                    # all non-integration tests
pytest -m "not gpu and not integration"   # CPU tests only
pytest -m integration                     # requires running backend
```

## Code Quality

```bash
ruff check src/ tests/          # lint
ruff format --check src/ tests/ # format check
mypy src/                       # type check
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

## License

By contributing, you agree that your contributions will be licensed under the Apache-2.0 License.
```

### 1.6 Create Issue Templates

**`.github/ISSUE_TEMPLATE/bug_report.yml`:**
```yaml
name: Bug Report
description: Report a bug in goop-face
labels: ["bug"]
body:
  - type: textarea
    id: description
    attributes:
      label: Description
      description: What happened?
    validations:
      required: true
  - type: textarea
    id: reproduce
    attributes:
      label: Steps to Reproduce
      description: How can we reproduce this?
      placeholder: |
        1. Run `goop-face protect photo.jpg --local`
        2. ...
    validations:
      required: true
  - type: textarea
    id: expected
    attributes:
      label: Expected Behavior
    validations:
      required: true
  - type: textarea
    id: actual
    attributes:
      label: Actual Behavior
    validations:
      required: true
  - type: input
    id: version
    attributes:
      label: goop-face version
      placeholder: "0.1.0"
    validations:
      required: true
  - type: dropdown
    id: tier
    attributes:
      label: Protection tier
      options:
        - local
        - server
        - auto
  - type: dropdown
    id: mode
    attributes:
      label: Protection mode
      options:
        - stealth
        - balanced
        - maximum
  - type: textarea
    id: environment
    attributes:
      label: Environment
      placeholder: |
        OS: macOS 26.2 / Ubuntu 24.04
        Python: 3.12.3
        CPU: Apple M4 / x86_64
  - type: textarea
    id: logs
    attributes:
      label: Logs / Error Output
      render: shell
```

**`.github/ISSUE_TEMPLATE/feature_request.yml`:**
```yaml
name: Feature Request
description: Suggest an improvement or new feature
labels: ["enhancement"]
body:
  - type: textarea
    id: problem
    attributes:
      label: Problem Statement
      description: What problem does this solve?
    validations:
      required: true
  - type: textarea
    id: solution
    attributes:
      label: Proposed Solution
    validations:
      required: true
  - type: textarea
    id: alternatives
    attributes:
      label: Alternatives Considered
  - type: dropdown
    id: area
    attributes:
      label: Area
      options:
        - CLI
        - Python API
        - MCP Server
        - Face Detection
        - Protection Quality
        - Other
```

**`.github/ISSUE_TEMPLATE/config.yml`:**
```yaml
blank_issues_enabled: false
contact_links:
  - name: Security Vulnerability
    url: https://github.com/kobepaw/goop-face/blob/master/SECURITY.md
    about: Report security issues privately (do not use public issues)
```

**`.github/PULL_REQUEST_TEMPLATE.md`:**
```markdown
## Summary
<!-- What does this PR do? -->

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Breaking change
- [ ] Documentation
- [ ] CI/CD

## Testing
- [ ] Added/updated tests
- [ ] All existing tests pass
- [ ] Tested locally with CLI (if applicable)
- [ ] Tested MCP server (if applicable)

## Checklist
- [ ] `ruff check` passes
- [ ] `mypy src/` passes
- [ ] CHANGELOG.md updated
```

### 1.7 Commit and PR

```bash
git add SECURITY.md CHANGELOG.md CODE_OF_CONDUCT.md CONTRIBUTING.md \
       .github/ISSUE_TEMPLATE/ .github/PULL_REQUEST_TEMPLATE.md pyproject.toml
git commit -m "docs: add community files and metadata for v0.1.0 release"
git push origin release/v0.1.0
gh pr create --base master --title "Prepare v0.1.0 open source release" \
  --body "Adds SECURITY.md, CHANGELOG.md, CODE_OF_CONDUCT.md, CONTRIBUTING.md, issue/PR templates, and pyproject.toml metadata fixes."
gh pr merge --squash --delete-branch
```

---

## Phase 2: PyPI Setup (~30 min)

These are manual steps in the browser.

### 2.1 Register on PyPI
1. Go to https://pypi.org/account/register/ (if no account exists)
2. Also register at https://test.pypi.org/account/register/

### 2.2 Configure Trusted Publishing
1. Go to https://pypi.org/manage/account/publishing/
2. Add a new pending publisher:
   - PyPI project name: `goop-face`
   - Owner: `kobepaw`
   - Repository: `goop-face`
   - Workflow name: `release.yml`
   - Environment name: `pypi`

### 2.3 Create GitHub Environment
1. Go to https://github.com/kobepaw/goop-face/settings/environments
2. Create environment named `pypi`
3. Add deployment branch rule: only `master`

### 2.4 Repository Settings
1. Go to repo Settings > General:
   - Description: "Privacy-preserving facial protection — detect and protect faces locally using adversarial perturbations. CLI, Python API, and MCP agent skill."
   - Topics: `facial-recognition`, `privacy`, `mcp`, `adversarial-machine-learning`, `python`, `onnx`, `insightface`, `ai-safety`, `privacy-tools`
   - Enable Discussions
   - Enable "Automatically delete head branches"
2. Go to Settings > Branches:
   - Add branch protection rule for `master`
   - Require PR reviews (1 reviewer)
   - Require status checks: Lint, Test, Type Check

### 2.5 Verify Build Locally

```bash
cd ~/code/goop-face
source .venv/bin/activate
pip install build
python -m build
ls -lh dist/
# Should see: goop_face-0.1.0-py3-none-any.whl (~20MB)
# Test install:
pip install dist/goop_face-0.1.0-py3-none-any.whl --force-reinstall
goop-face detect --help
goop-face-mcp --help  # should print and wait for stdin
```

---

## Phase 3: Tag and Release (~15 min)

```bash
cd ~/code/goop-face
git checkout master && git pull
git tag -a v0.1.0 -m "v0.1.0: Initial public release — local ONNX protection, MCP agent skill, CLI"
git push origin v0.1.0
```

This triggers `release.yml` which will:
1. Run the test suite
2. Verify tag matches pyproject.toml version
3. Build wheel + sdist
4. Publish to PyPI via trusted publishing
5. Create GitHub Release with auto-generated notes

Monitor at: https://github.com/kobepaw/goop-face/actions

Verify at: https://pypi.org/project/goop-face/

Test install from PyPI:
```bash
pip install goop-face
goop-face --help
```

---

## Phase 4: MCP Ecosystem Listings (~1 hour)

Submit after PyPI is confirmed live.

### 4.1 awesome-mcp-servers (highest priority)
- Fork https://github.com/punkpeye/awesome-mcp-servers
- Add entry under appropriate category (Image Processing or Privacy/Security)
- Submit PR with:
  - Name: goop-face
  - Description: Privacy-preserving facial protection — detect faces locally, protect from recognition systems
  - Link: https://github.com/kobepaw/goop-face

### 4.2 Smithery.ai
- Go to https://smithery.ai and submit the server
- Provide the stdio config from README

### 4.3 Other directories
- https://glama.ai/mcp/servers — submit listing
- https://mcp.so — community directory

---

## Phase 5: Announce (~2 hours, after demo materials)

### 5.1 Demo Materials (create first)

Before/after images:
- Download 2-3 face photos from Unsplash (permissive license)
- Run each through stealth/balanced/maximum modes
- Save originals + protected versions for side-by-side comparison

CLI recording:
```bash
brew install asciinema  # if not installed
asciinema rec demo.cast
# Record: pip install goop-face && goop-face detect photo.jpg && goop-face protect photo.jpg --local
asciinema upload demo.cast
```

### 5.2 Announcements

**Hacker News** (Tuesday-Thursday, 8-10am ET):
- Title: "Show HN: goop-face -- Protect your photos from facial recognition, locally"
- Link: https://github.com/kobepaw/goop-face
- Be available to answer comments for 2-3 hours

**Reddit** (post to each):
- r/MachineLearning — "Project: goop-face — adversarial perturbation tool for facial privacy"
- r/privacy — "Open source tool to protect your photos from facial recognition"
- r/Python — "goop-face: privacy-preserving face protection with MCP agent integration"

**Twitter/X:**
- Thread: problem → solution → demo images → install command → link

---

## Checklist Summary

```
Phase 1: Community Files
[ ] pyproject.toml metadata fixes (urls, keywords, classifiers)
[ ] SECURITY.md
[ ] CHANGELOG.md
[ ] CODE_OF_CONDUCT.md
[ ] CONTRIBUTING.md
[ ] .github/ISSUE_TEMPLATE/bug_report.yml
[ ] .github/ISSUE_TEMPLATE/feature_request.yml
[ ] .github/ISSUE_TEMPLATE/config.yml
[ ] .github/PULL_REQUEST_TEMPLATE.md
[ ] Commit, PR, merge

Phase 2: PyPI Setup
[ ] PyPI account + test.pypi.org account
[ ] Trusted publisher configured
[ ] GitHub pypi environment created
[ ] Repo settings (description, topics, discussions, branch protection)
[ ] Build verified locally

Phase 3: Release
[ ] Tag v0.1.0
[ ] release.yml completes successfully
[ ] Package live on PyPI
[ ] pip install goop-face works

Phase 4: Ecosystem
[ ] awesome-mcp-servers PR submitted
[ ] Smithery.ai listing
[ ] Other MCP directories

Phase 5: Announce
[ ] Before/after demo images
[ ] asciinema CLI recording
[ ] Hacker News Show HN
[ ] Reddit posts (3 subreddits)
[ ] Twitter/X thread
```
