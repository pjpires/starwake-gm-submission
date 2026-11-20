# Starwake Game Master

Starwake GM (Game Master) is an AI project for Starwake, a simulated multiplayer space strategy game. It investigates reports and alerts, acts within its permissions, and verifies the outcome in the simulator.

## Development

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and [gitleaks](https://github.com/gitleaks/gitleaks).

```sh
uv sync
git config core.hooksPath .githooks   # gitleaks scans staged changes before each commit
uv run ruff check
uv run pytest
```

CI runs lint and tests on every pull request and on `main`, and scans the full history with gitleaks.

## Provenance

Parts of the simulator adapt the course's [Meridian reference implementation](https://github.com/luisnoronha/gen-ai-course/tree/main/meridian), as the project brief allows. Each adapted module is listed here.

| Module | Adapted from | What was kept |
|---|---|---|
