# Contributing to Nacra

Thank you for your interest in contributing to **Nacra**!

## Development Setup

Nacra uses [`uv`](https://docs.astral.sh/uv/) for dependency management and Python 3.11+.

```bash
git clone https://github.com/mendotaAI/nacra.git
cd nacra
uv sync --all-groups
```

## Running Checks

Before opening a pull request, please verify linting, formatting, and the test suite:

```bash
uv run ruff check src tests
uv run ruff format --check src tests
uv run pytest -q
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the same checks on Linux with Python 3.11, 3.12 and 3.13 for every push to `main` and every pull request. The tests need `git` 2.40 or newer.

## Releasing

1. Set `version` in `pyproject.toml` (for example `0.1.0`, or `0.2.0rc1` for a pre-release) and merge that to `main`.
2. Tag the merge commit with the same version and push the tag:

   ```bash
   git tag v0.1.0
   git push origin v0.1.0
   ```

[`.github/workflows/release.yml`](.github/workflows/release.yml) then runs the full CI, checks that the tag matches `pyproject.toml`, builds the wheel and sdist, publishes them to PyPI through Trusted Publishing, and creates a GitHub release with generated notes. No PyPI token is stored in the repository. PyPI never accepts the same version twice, so a failed or wrong release is fixed with a new version.

## Design Principles

Please review [docs/design.md](docs/design.md) and [docs/architecture.md](docs/architecture.md) before proposing architectural changes. Key invariants we preserve across all PRs:

1. **Policy neutrality:** Mechanisms belong in core; evaluation rules belong in user-authored CEL policies.
2. **Evidence integrity:** Non-genuine verdicts (`PENDING`, `VOID`, `INFRA`, `STALE`) must never carry numeric rewards.
3. **Human-only safety gates:** Destructive administrative actions, plan approvals, and verdict ratifications remain human-only and are never exposed over MCP.
4. **No secrets in logs or bundles:** Credentials live in `tmpfs` and spools are scrubbed before upload.

## Pull Requests

- Keep PRs focused and include unit or integration tests for new behavior.
- For large changes or new adapters, please open an issue first to discuss the design.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](LICENSE).
