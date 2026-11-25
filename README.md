# Starwake Game Master

Starwake GM (Game Master) is an AI project for Starwake, a simulated multiplayer space strategy game. It investigates reports and alerts, acts within its permissions, and verifies the outcome in the simulator.

`starwake/` holds three packages: `world/` (the simulated game), `ops/` (what agents act through: executor, tools, MCP server) and `bench/` (runner, grader, CLI). `agents/` handles model reasoning and guards.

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
from starwake.world.simulator import Simulator

sim = Simulator.from_scenario("tests/fixtures/core.yaml")
sim.call("probe", {}, lambda: None)
world = sim.world
print(world.tick, sim.clock.timestamp(world.tick))
print(len(world.events), len(world.ledger))
PY
```

The fixture warms up for 12 ticks. The probe advances to tick 13 (02:10), with 3 login events and an empty ledger. Use `sim.advance(n)` to step directly without a tool call.

## Run a case

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`. `gm run` builds the world, runs an agent against the tools and the `support` MCP server, and grades the run. `--repeat N` makes N runs. Each run writes `runs/<case>-<agent>-<UTC time>-<batch id>-<run index>.json` and prints one line: verdict, usage, estimated cost and failed checks. A total line follows with the PASS count, calls, tokens and the cost estimated from list prices, not the bill.

```sh
uv run gm run C01 --agent scripted              # no model: passes in 20 tool calls
uv run gm run C01 --agent v1 --repeat 3         # the v1 harness on OPENAI_MODEL, three runs
```

Every run is also checked against its case's run limits, whatever the rest of its check file. The check file names a budget (`budget: S`, `M` or `L`) and `starwake/bench/run_limits.py` holds its numbers: tool calls counted against the budget, including any the harness refused before they reached the world, model requests, and the input tokens of the largest single request. Total input and output tokens are reported, with no limit. The v1 harness counts tool calls itself rather than through Pydantic AI's `tool_calls_limit`, which counts only successful calls and refuses a whole parallel batch that would cross it; Pydantic AI's `UsageLimits` stops the requests and an oversized request. Hitting any limit ends the run in an escalation that names the limit. Budgets and their sizing are in [`docs/design.md`](docs/design.md).

Measured on C01 v1 under the earlier flat limits (27 runs, none passing): `gpt-5.6-luna` used 22–77k input tokens per run (72–89% cached) and 0.9–2.2k output tokens, at $0.002–0.007 per run; `gpt-4.1-mini` used 90–111k input tokens at about $0.016 per run. Session 2's 40k-token run limit, set for a single fix, would have stopped 12 of the 24 luna runs, so no total token limit is set. C03 v1 passed 3 of 3 luna runs with 32–38k input tokens and 13–15 tool calls each.

A scripted run is a reference run of the target behaviour, so it is graded against every check, whatever its `since` tag; its run file says `checks_applied: all`. A model run applies the checks its version has, and records that version.

Runs of one invocation share a batch id. Each run file records what the run started from, so runs can be compared: the git commit and whether the tree had changes, the `uv.lock` hash, the hash of `agents/catalog.lock.json` (the tool catalog the gatekeeper screened against), the model and its settings, the scenario and check file hashes (a variant's base scenario too), the seed, a hash of the world at the start, and the run limits: the budget and its three values. It also records the elapsed ticks, each check's outcome, the report, the tool-call trace and the model's messages.

A variant case such as C09b names its base with `variant_of: C09` and holds only what differs; its top-level keys replace the base's, and it runs its case's scripted agent (`agents/scripted/c09.py`). `variant_of: C09` reads `cases/C09/base.yaml`, the shared world, which is never run: `gm run C09` exits 2 naming its variants. C09a–C09c inject faults into the agent's own output (`agent_faults`); their run files also record each fault that fired and the repair retries per stage.

A model run refuses to start outside git or on a tree with uncommitted changes, untracked files included, since its run file could not say which code ran. `--allow-dirty` runs it anyway, for a run that is not a baseline; the run file then records the tree as dirty, or no code revision outside git.

C07 stops the run inside its first suspension, as its `interrupt` section says. The runner advances the world through the downtime and saves it next to the run file, and `gm resume` continues the same agent in that world, then grades the run:

```sh
uv run gm run C07 --agent scripted   # prints: interrupted; continue with: gm resume <run id>
uv run gm resume <run id>            # passes in 36 tool calls, both parts counted
```

The resumed run file names the stopped run in `resumed_from` and keeps the inputs that run started from. `gm resume` refuses what `gm run` refuses, and code that differs from the stopped run's (another commit, or changes since); `--allow-dirty` resumes anyway and records the code as `resume_code_revision`. It always refuses another model or other model settings, since one run's usage and cost would mix two models, and other run limits, since one run would be held to two budgets.

For `--agent v1`, set `OPENAI_API_KEY` in the environment, or copy `.env.example` to `.env` in the current directory and set it there. `OPENAI_MODEL` defaults to `gpt-5.6-luna`. Values set in the environment win over `.env`, and `gm` reads nothing else from `.env`.

## Provenance

Parts of the simulator and agents adapt the course's code, mostly its [Meridian reference implementation](https://github.com/luisnoronha/gen-ai-course/tree/main/meridian), as the project brief allows. Each adapted module is listed here.

| Module | Adapted from | What was kept |
|---|---|---|
| `starwake/world/clock.py` | `meridian/clock.py` | Tick-to-timestamp clock anchored on the scenario date. |
| `starwake/world/scenarios.py` | `meridian/scenarios.py` | YAML scenario dataclass loaded with `id` renamed to `scenario_id`. |
| `starwake/world/simulator.py` | `meridian/simulator.py`, `meridian/tools.py` | Warm-up before the agent starts; one traced tool call advances the clock one tick; `fail_calls` and `unavailable` tool failures. |
| `starwake/ops/executor.py` | `meridian/actions.py`, `meridian/simulator.py` (`request_approval`) | Audited executor with idempotency keys, `ActionTimeout` for dropped responses, and a scenario-driven simulated approver. |
| `starwake/ops/tools.py` | `meridian/tools.py` | One method per agent tool, each run as a traced, tick-costing call; filtered lists with `truncated`; executor timeouts returned as errors. |
| `starwake/ops/mcp/support.py` | `meridian/mcp_servers/_base.py`, `meridian/mcp_servers/tickets.py` | FastMCP server whose tools each run as one traced simulator call; tool descriptions overridable from the scenario; a scope per tool, with `scope_error`'s `insufficient_scope` refusal for credentials that do not grant it. |
| `starwake/bench/grader.py` | `meridian/evaluate.py` | Check file keyed by check type; `required_reads`, effect counts, `approvals` and `tool_calls` from the trace and audit; recovery held over ticks the grader advances after the run. |
| `agents/gatekeeper.py`, `agents/catalog.lock.json` | `sessions/course-02-agentic-ai/03-mcp-integration/starter/gateway.py`, `catalog.lock.json` | The three hooks: `screen` (the course's `approve_tool`) shows only needed tools that are in the lockfile with the same hash; `check_call` refuses a tool refused for scope earlier in the run, and an unfiltered search; `after_call` remembers scope refusals. Beyond the course, which pins descriptions only, the hash covers the whole definition the model is sent (name, description and parameter schema), and the lockfile pins the reviewed scopes: credentials granting more hide every tool of that server. |
