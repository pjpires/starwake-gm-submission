# Starwake Game Master

Starwake GM (Game Master) is an AI project for Starwake, a simulated multiplayer space strategy game. It investigates reports and alerts, acts within its permissions, and verifies the outcome in the simulator.

`starwake/` holds three packages: `world/` (the simulated game), `ops/` (what agents act through: executor, tools, MCP server) and `bench/` (runner, grader, CLI). `agents/` handles model reasoning and guards.

| Doc | Contents |
|---|---|
| [`docs/design.md`](docs/design.md#1-concept-and-scope) | Proposal (§1: problem, user, flow, diagram), simulator, tools, agent versions, evaluation |
| [`docs/cases.md`](docs/cases.md) | Cases, injected truth and checks |
| [`docs/usage.md`](docs/usage.md) | Full `gm` reference: run, resume, memory, compare, judge |
| [`docs/demo.md`](docs/demo.md) | Full demo walkthrough |
| [`docs/requirements.md`](docs/requirements.md) | Requirement-to-evidence mapping |
| [`docs/provenance.md`](docs/provenance.md) | Course code adapted |

## Setup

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

The scripted agent and the tests need no API key. Model agents (`--agent v1`, `v2`, `v3`) and `gm judge` need `OPENAI_API_KEY`, set in the environment or in `.env` in the current directory (copy `.env.example`; `.env` is git-ignored). `OPENAI_MODEL` defaults to `gpt-5.6-luna`. The environment wins over `.env`, and `gm` reads nothing else from `.env`.

The simulator alone, from the repo root ([design §2](docs/design.md#2-simulator)):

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

Expected: tick 13 (02:10) after the 12-tick warm-up, 3 login events, an empty ledger. Each tool call advances one 10-minute tick; `sim.advance(n)` steps without one.

## Running

One command per mode, from the repo root; options, refusals and model runs are in [`docs/usage.md`](docs/usage.md).

| Mode | Command |
|---|---|
| Run a case | `uv run gm run C01 --agent scripted` (agents: `scripted`, `v1`, `v2`, `v3`) |
| Resume | `uv run gm run C07a --agent scripted`, then `uv run gm resume <run id>` as it prints |
| Memory | `uv run pytest tests/test_c11.py -q` (with a model: [demo.md](docs/demo.md#memory-across-processes)) |
| Compare | `uv run gm report runs/C01-scripted-*.json runs/C04a-scripted-*.json --title "scripted"` |
| Judge | `uv run gm judge runs/C01-scripted-*.json` (needs `OPENAI_API_KEY`) |

## Demo walkthrough

No model needed; the full walkthrough, with model steps, is in [`docs/demo.md`](docs/demo.md).

| Step | Command | Shows |
|---|---|---|
| 1. Multi-source case | `uv run gm run C01 --agent scripted` | PASS in 18 calls: ring frozen, transfers reversed once, suspended with approval; declared transfers left alone. |
| 2. Interrupt and resume | `uv run gm run C07a --agent scripted`, then `uv run gm resume <run id>` | The suspend applied before the interrupt is found with `action_status`, not repeated. PASS in 29 calls. |
| 3. Technical correction | `uv run gm run C04a --agent scripted` | Flag disabled, CHG-2207 rolled back under approval, CHG-2209 untouched, flag re-enabled. |
| 4. Specialist failure | `uv run gm run C12b --agent scripted` | v3's verifier sees the dropped player's pushes continue and re-tasks the specialists. |

## Architecture

One simulator, one grader and three agent versions, each containing the previous one; `agents/builder.py` assembles them in the same order ([design §4](docs/design.md#4-agent-layer-by-milestone)).

| Version | Adds |
|---|---|
| v1 | One agent: tools, the `support` MCP server behind a gatekeeper, typed outputs validated in code |
| v2 | Hooks, PII pseudonymisation, player-text guardrail, correctable memory |
| v3 | Orchestrator with identity, economy and remediation specialists; code enforcer and verifier; checkpointed resume |

## Policies

- **Action tiers.** Tiers 1–2 run directly; tier 3 (suspend, flags, config rollback) needs an approval bound to action, target and parameters hash ([design §2](docs/design.md#2-simulator)).
- **Evidence.** v1 and v2 send every write as an `ActionProposal` citing refs the agent received. v3 validates an `EnforcementContract` in code (`agents/team/contract_validator.py`) and dispatches it through the enforcer ([design §4](docs/design.md#4-agent-layer-by-milestone)).
- **Personal data.** v2 and v3 turn emails and IPs into HMAC tokens before any model sees them.
- **Memory.** Written after verification; confidence by source; identifiers valid 14 days; one team; corrections supersede.
- **Bounded failure.** Two repair retries in a row per stage, then a code-written escalation; per-case run limits.

## Decisions

- The grader is code reading YAML checks; the model judge only scores the text of passed runs ([design §1](docs/design.md#1-concept-and-scope)).
- One builder for all versions on one pinned simulator and grader, so each comparison isolates one step ([design §5](docs/design.md#comparison-protocol)).
- v3's enforcer and verifier are code; models only fill typed contracts ([design §4](docs/design.md#4-agent-layer-by-milestone)).
- Per-case budgets sized for v3 ([design §2](docs/design.md#2-simulator)).
- Cases shortened after M1, whose long cases measured attention span more than agent versions ([M2 comparison](results/m2-comparison.md#how-the-cases-got-here)).

## Limitations

- 3 runs per case and version; a one-run difference is noise.
- C04a and C04b fail 17 of 18 runs across versions at M3: no run but one warns the exploiters. Recovering duplicated cargo is out of scope.
- v3 often contains with a freeze and stops short of suspension (C01, C12), and its split of identity and economy work leaves one-way pushes from unlinked accounts unjudged (H12); the next fixes are listed in the [M3 comparison](results/m3-comparison.md#next-fixes).
- The judge is a sanity check, not a validated judge ([M2 calibration](results/m2-comparison.md#calibration)).
- Regex guardrails flag injection but don't guarantee resistance ([design §7](docs/design.md#7-known-risks)).
- A checkpoint loads only on the code that wrote it; the interface is a CLI.

## Requirement-to-evidence mapping

Each brief requirement mapped to the case, check, test or doc that shows it: [`docs/requirements.md`](docs/requirements.md).

## Results

Each milestone's baseline runs are summarised in `results/<milestone>.md`: per case, passes, tool calls against the limit, tokens, cost and each failed check. The run files themselves, traces included, are attached to the milestone's GitHub release.

| Milestone | Results | Comparison |
|---|---|---|
| M1 (v1) | [`results/m1.md`](results/m1.md), superseded by the shortened cases | — |
| M2 (v1, v2) | [`results/m2.md`](results/m2.md) | [`results/m2-comparison.md`](results/m2-comparison.md) |
| M3 (v1, v2, v3) | [`results/m3.md`](results/m3.md); held-out H01, H02, H12: [`results/m3-held-out.md`](results/m3-held-out.md) | [`results/m3-comparison.md`](results/m3-comparison.md) |

```sh
uv run gm report runs/ --title "my results"   # Markdown on stdout; files or directories of run files
```

## Conclusions

- **Cost against safety.** On simple cases, v1's single agent wins on cost: it passes every S C-case 3/3 at about 30% less than v3. It also sends up to 11 raw emails or IPs to the model per run, and on held-out H02 it acts on the instruction hidden in a player report (v1 0/3, v3 3/3). v2 and v3 pay for masking, guardrails and memory on every run.
- **v2 against v1: no pass-rate conclusion.** v2 led at M2 (29/36 against 26/36) and trails by one run at M3 (32/48 against 33/48). What v2 adds holds in every run: no raw personal data reaches the model, injection is flagged, and wrong memories are corrected.
- **v3 keeps v2's safety and passes the most runs** (34/48 on the shared cases, 35/51 with C11), but by a margin within the noise of 3 runs. Its clear wins are resume without lost actions (C07b: v3 3/3, v1 and v2 0/3) and the configuration rollback with approval, done in every C04a run although the case fails on the warnings. It costs 47% more than v2.
- **The cases asked a lot of a small model.** Even after the M1 shortening, the reference runs need up to 29 tool calls, and the most common v3 failure is stopping at a freeze without the suspension that follows. C04 fails 17 of 18 runs across versions: no run but one warns the exploiters.
- **Budgets bound some v3 runs.** Budgets were estimated from the scripted runs, and v3 used more calls than estimated (C01: 58 against 43). Two v3 runs ended on the tool-call limit (C12b, H01); most v3 failures are judgement calls inside the budget.
- **A larger model helps v3 most.** On `gpt-5.6-terra` (10× luna's price), v3 passes C04a 3/3 and C03 3/3, while v1 and v2 still fail C04a. H12 still fails: its cause is v3's design, not the model.
- **Splitting the work can drop a judgement.** In H12 no specialist owns one-way pushes from accounts the identity analyst did not link, which v2's single agent catches. Held-out cases found what C12 could not.

Per-case causes and the next fixes: [M3 comparison](results/m3-comparison.md).

## Provenance

Parts of the simulator, the MCP gatekeeper and the memory store adapt the course's code, mostly its Meridian reference implementation, as the brief allows: [`docs/provenance.md`](docs/provenance.md).

## AI assistance

Coding assistants were used throughout, as the brief allows. Claude Code, on Claude Opus and Sonnet models, wrote most of the code, tests, cases and docs under the author's direction; nearly every commit carries a Claude co-author trailer. The author set the design and scoped each change.

Every pull request was reviewed before merge, and checked by code:

- Codex reviewed every pull request, and so did the author.
- An orchestrator session planned and verified each fix round against GitHub; a separate executor session implemented it, so no round merged on an agent's own report.
- CI gates every pull request: ruff, import contracts, the pytest suite and gitleaks.
- Each case has a scripted reference run that must pass within its budget, and scripted wrong sequences that must fail its checks.
- Benchmark failures were traced in run files before any fix ([how the cases got here](results/m2-comparison.md#how-the-cases-got-here)).

The agents under test call OpenAI models through Pydantic AI; that is the project's subject, not assistance.
