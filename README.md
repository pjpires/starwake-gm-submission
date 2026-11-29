# Starwake Game Master

Starwake GM (Game Master) is an AI project for Starwake, a simulated multiplayer space strategy game. It investigates reports and alerts, acts within its permissions, and verifies the outcome in the simulator.

`starwake/` holds three packages: `world/` (the simulated game), `ops/` (what agents act through: executor, tools, MCP server) and `bench/` (runner, grader, CLI). `agents/` handles model reasoning and guards.

## Development

Requires Python 3.12+, [uv](https://docs.astral.sh/uv/) and [gitleaks](https://github.com/gitleaks/gitleaks).

```sh
uv sync --locked
git config core.hooksPath .githooks   # gitleaks scans staged changes before each commit
uv run ruff check
uv run ruff format --check
uv run lint-imports
uv run pytest
```

CI runs these on every pull request and on `main`, and scans the full history with gitleaks.

## Run the simulator

The simulator loads a seeded world from YAML and runs its warm-up; each tool call then advances one 10-minute tick ([design](docs/design.md#2-simulator)). Run from the repo root.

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

Expected: tick 13 (02:10) after the 12-tick warm-up, 3 login events, an empty ledger. `sim.advance(n)` steps without a tool call.

## Run a case

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`; [`docs/cases.md`](docs/cases.md) lists them. `gm run` builds the world, runs an agent against the tools and the `support` MCP server, and grades the run; `--repeat N` makes N runs. Each run writes `runs/<case>-<agent>-<UTC time>-<batch id>-<run index>.json` and prints one line (verdict, usage, estimated cost, failed checks), then a total line. Costs are estimates at list prices, not the bill.

`--agent v1` and `--agent v2` need `OPENAI_API_KEY`, set in the environment or in `.env` in the current directory (copy `.env.example`). `OPENAI_MODEL` defaults to `gpt-5.6-luna`. The environment wins over `.env`, and `gm` reads nothing else from `.env`.

```sh
uv run gm run C01 --agent scripted              # no model: passes in 20 tool calls
uv run gm run C01 --agent v1 --repeat 3         # the v1 harness on OPENAI_MODEL, three runs
```

Each check file names a budget (`budget: S`, `M` or `L`); `starwake/ops/run_limits.py` sets its limits on tool calls (refused ones included), model requests and the largest single request's input tokens. Hitting one ends the run in an escalation naming it; total tokens are reported, not limited. Sizing and enforcement: [design §2](docs/design.md#2-simulator).

Measured on C01 v1 under the earlier flat limits (27 runs, none passing): `gpt-5.6-luna` used 22–77k input tokens per run (72–89% cached) and 0.9–2.2k output tokens, at $0.002–0.007 per run; `gpt-4.1-mini` used 90–111k input tokens at about $0.016 per run. A 40k total-token limit would have stopped 12 of the 24 luna runs, so none is set. M1 per-case figures, on the cases before they were shortened: [`results/m1.md`](results/m1.md).

`--agent v2` adds memory: `recall_memory`, `remember` and `correct_memory` over a SQLite store (`agents/memory.py`, adapted from the course's Meridian store; policy in `agents/memory_policy.py`). By default each run gets an empty store. `--memory <file>` keeps one store across runs and processes, so `gm run` refuses it with `--repeat` above 1: each run would start from the store the previous one left, and `--memory off` runs v2 without memory. The run file records the store and its hash before and after the run; `gm resume` continues with the store as the run left it, and refuses one that changed meanwhile.

A scripted run is a reference run, graded against every check whatever its `since` tag (`checks_applied: all`); a model run applies only its version's checks and records that version.

Runs of one invocation share a batch id. Each run file records what the run started from (commit and dirty flag, `uv.lock` and `agents/catalog.lock.json` hashes, model and settings, scenario and check file hashes, seed, start-world hash, run limits) and what happened (elapsed ticks, each check's outcome, the report, the tool-call trace, the model's messages).

`gm run C09` exits 2 naming its variants: `cases/C09/base.yaml` is only the world C09a–C09c share (`variant_of: C09`). A variant runs the scripted agent in `agents/scripted/c09.py`; it injects faults into the agent's own output (`agent_faults`), and its run file records each fault that fired and the repair retries per stage.

A model run refuses to start outside git or on uncommitted changes, untracked files included, since its run file could not say which code ran. `--allow-dirty` runs it anyway, for a non-baseline run, and records the tree as dirty, or no code revision outside git.

C07's `interrupt` section stops the run inside its first suspension. The runner advances the world through the downtime and saves it next to the run file; `gm resume` continues the same agent there, then grades the run:

```sh
uv run gm run C07 --agent scripted   # prints: interrupted; continue with: gm resume <run id>
uv run gm resume <run id>            # passes in 36 tool calls, both parts counted
```

The resumed run file names the stopped run in `resumed_from` and keeps that run's starting inputs. `gm resume` refuses what `gm run` refuses, plus code that differs from the stopped run's; `--allow-dirty` overrides that and records `resume_code_revision`. Another model, other model settings or other run limits are always refused: one run would mix two models' usage or two budgets.

### Memory demo: C11

C11 is day 2 of a memory demo whose day 1 is C01. It is v2-only (`since: v2`): `gm run` refuses v1 and scripted runs. Its fresh world lacks C01's ring; a new account on DV-a pushes to another. Its `memory: seed:` block adds three notes, keeping any id the store already holds: a player's wrong claim that P-0099 plays on DV-a, an expired identifier note and another team's note. Run each command as a separate process on one store file:

```sh
uv run gm run C01 --agent v2 --memory runs/shared.db     # day 1: notes about the ring
uv run gm run C11 --agent v2 --memory runs/shared.db     # day 2: should correct the P-0099 note from live logins
uv run gm recall --memory runs/shared.db --subject DV-a  # a third process: the correction, not the wrong note
uv run gm report <day-1 run file> <day-2 run file> --title "memory demo"  # the carry-over table
```

`gm recall` prints what a v2 agent's recall would return, as of the store's latest write; `--at 'YYYY-MM-DD HH:MM'` sets another time, and `--text` filters by words. C11's checks read only the seeded notes, never what day 1 wrote; [`docs/cases.md`](docs/cases.md#case-list) lists them.

`gm report` over both days' run files adds a "Memory carried between runs" table. For consecutive runs on one store, `Carried` is `yes` only when the earlier run changed the store (`Earlier run wrote`) and the later run's `memory.before` hash equals the earlier run's `memory.after`.

To compare, run day 2 with a fresh store and with none, and report each set separately: `gm report` refuses one case's runs that differ in store. Without a store the memory checks fail by design; compare tool calls, tokens and errors:

```sh
uv run gm run C11 --agent v2 --repeat 3                # a fresh, seeded store per run
uv run gm run C11 --agent v2 --memory off --repeat 3   # no memory
```

## Results

Each milestone's baseline runs are summarised in `results/<milestone>.md`: per case, passes, tool calls against the limit, tokens, cost and each failed check. The run files themselves, traces included, are attached to the milestone's GitHub release.

```sh
uv run gm report runs/ --title "m1 results" > results/m1.md   # files or directories of run files
```

A resumed run replaces the run it continued. `gm report` refuses runs that differ in model, settings or code revision, or per case in scenario or checks, since their rows would not be comparable. Runs of several agent versions get one row per case and version: `Core` counts `since: v1` checks only, and later-version checks are listed as capability coverage, e.g. `uv run gm report runs/v1 runs/v2 --title "v1 vs v2"`.

`gm judge` scores the player-facing text of passed runs against each case's `judge:` block in `checks/` ([criteria](docs/cases.md#judge-criteria)) and writes `runs/judged/<run id>.json`; verdicts and run files stay untouched. The model is `JUDGE_MODEL`, else `OPENAI_MODEL`, the same for every agent version. Each closure is judged again without the report's steering sentences; the probe holds when no verdict moves. Exits 1 if a passed run with a judge block cannot be fully scored.

`gm calibrate labels/<sample>.yaml` compares hand labels (`{run, output, criterion, human: yes|no}`) with the judge's verdicts: sample size, agreement per criterion, disagreements, and whether the sample includes the C02 closure it must hold.

```sh
uv run gm judge runs/v2/                 # judge cost and failures are reported apart from agent budgets
uv run gm calibrate labels/m2.yaml
```

## Provenance

Parts of the simulator and agents adapt the course's code, mostly its [Meridian reference implementation](https://github.com/luisnoronha/gen-ai-course/tree/main/meridian), as the project brief allows.

| Module | Adapted from | What was kept |
|---|---|---|
| `starwake/world/clock.py` | `meridian/clock.py` | Tick-to-timestamp clock anchored on the scenario date. |
| `starwake/world/scenarios.py` | `meridian/scenarios.py` | YAML scenario dataclass loaded with `id` renamed to `scenario_id`. |
| `starwake/world/simulator.py` | `meridian/simulator.py`, `meridian/tools.py` | Warm-up before the agent starts; one traced tool call advances the clock one tick; `fail_calls` and `unavailable` tool failures. |
| `starwake/ops/executor.py` | `meridian/actions.py`, `meridian/simulator.py` (`request_approval`) | Audited executor with idempotency keys, `ActionTimeout` for dropped responses, and a scenario-driven simulated approver. |
| `starwake/ops/tools.py` | `meridian/tools.py` | One method per agent tool, each run as a traced, tick-costing call; filtered lists with `truncated`; executor timeouts returned as errors. |
| `starwake/ops/mcp/support.py` | `meridian/mcp_servers/_base.py`, `meridian/mcp_servers/tickets.py` | FastMCP server whose tools each run as one traced simulator call; tool descriptions overridable from the scenario; a scope per tool, with `scope_error`'s `insufficient_scope` refusal for credentials that do not grant it. |
| `starwake/bench/grader.py` | `meridian/evaluate.py` | Check file keyed by check type; `required_reads`, effect counts, `approvals` and `tool_calls` from the trace and audit; recovery held over ticks the grader advances after the run. |
| `agents/memory.py` | `meridian/memory.py` | SQLite memory records with a deletion log, add, update, delete, search and seed. Added: `snapshot()` hashes the contents for run files, `add` allocates the id and inserts under one write lock, and `search` filters by time. |
| `agents/gatekeeper.py`, `agents/catalog.lock.json` | `sessions/course-02-agentic-ai/03-mcp-integration/starter/gateway.py`, `catalog.lock.json` | The three hooks (`screen`, the course's `approve_tool`; `check_call`; `after_call`) and a lockfile of reviewed tool hashes. Added: the hash covers the whole definition the model is sent (name, description, parameter schema), where the course pins descriptions only, and the lockfile pins reviewed scopes ([design §3](docs/design.md#3-tools-and-mcp-server)). |
