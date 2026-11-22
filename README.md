# Starwake Game Master

Starwake GM (Game Master) is an AI project for Starwake, a simulated multiplayer space strategy game. It investigates reports and alerts, acts within its permissions, and verifies the outcome in the simulator.

`starwake/` contains the game world and its interfaces (tools, MCP server, grader). `agents/` handles model reasoning and guards.

## Development

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and [gitleaks](https://github.com/gitleaks/gitleaks).

```sh
uv sync
git config core.hooksPath .githooks   # gitleaks scans staged changes before each commit
uv run ruff check
uv run pytest
```

CI runs lint and tests on every pull request and on `main`, and scans the full history with gitleaks.

## Run the simulator

The simulator loads a seeded world from YAML and runs its warm-up. Each 10-minute tick produces resources and generates seeded logins. Transport, lifecycle, scripted behavior, abuse, and alerts run in tick phases. Run from the repo root.

```sh
uv run --locked python - <<'PY'
from starwake.simulator import Simulator

sim = Simulator.from_scenario("tests/fixtures/core.yaml")
sim.call("probe", {}, lambda: None)
world = sim.world
print(world.tick, sim.clock.timestamp(world.tick))
print(len(world.events), len(world.ledger))
PY
```

The fixture warms up for 12 ticks. The probe advances to tick 13 (02:10), with 3 login events and an empty ledger. Use `sim.advance(n)` to step directly without a tool call.

## Run a case

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`. `starwake.runner` builds the world, runs an agent against the tools and the `support` MCP server, then grades the run. The scripted C01 run uses no model:

```sh
uv run --locked python - <<'PY'
from agents.scripted import c01
from starwake import runner

result = runner.run(runner.load_case("C01"), c01.correct, agent_version="v1")
print(result.grade.passed, result.tool_calls, result.usage.model_requests)
PY
```

It prints `True 31 0`: a pass in 31 of the 40 tool calls, with no model requests.

## Provenance

Parts of the simulator adapt the course's [Meridian reference implementation](https://github.com/luisnoronha/gen-ai-course/tree/main/meridian), as the project brief allows. Each adapted module is listed here.

| Module | Adapted from | What was kept |
|---|---|---|
| `starwake/clock.py` | `meridian/clock.py` | Tick-to-timestamp clock anchored on the scenario date. |
| `starwake/scenarios.py` | `meridian/scenarios.py` | YAML scenario dataclass loaded with `id` renamed to `scenario_id`. |
| `starwake/simulator.py` | `meridian/simulator.py`, `meridian/tools.py` | Warm-up before the agent starts; one traced tool call advances the clock one tick; `fail_calls` and `unavailable` tool failures. |
| `starwake/executor.py` | `meridian/actions.py`, `meridian/simulator.py` (`request_approval`) | Audited executor with idempotency keys, `ActionTimeout` for dropped responses, and a scenario-driven simulated approver. |
| `starwake/tools.py` | `meridian/tools.py` | One method per agent tool, each run as a traced, tick-costing call; filtered lists with `truncated`; executor timeouts returned as errors. |
| `starwake/mcp/support.py` | `meridian/mcp_servers/_base.py`, `meridian/mcp_servers/tickets.py` | FastMCP server whose tools each run as one traced simulator call; tool descriptions overridable from the scenario. |
| `starwake/grader.py` | `meridian/evaluate.py` | Check file keyed by check type; `required_reads`, effect counts, `approvals` and `tool_calls` from the trace and audit; recovery held over ticks the grader advances after the run. |
