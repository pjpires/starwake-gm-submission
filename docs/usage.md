# Starwake GM: usage

Full reference for the `gm` command. Setup is in the [README](../README.md#setup). Run from the repo root.

## Run a case

A case is `cases/<id>/scenario.yaml` plus `checks/<id>.yaml`. `gm run` builds the world, runs an agent against the tools and the `support` MCP server, and grades the run.

```sh
uv run gm run C01 --agent scripted        # no model: PASS in 18 tool calls
uv run gm run C01 --agent v3 --repeat 3   # the v3 team on OPENAI_MODEL, three runs
```

| Agent | What runs |
|---|---|
| `scripted` | The case's model-free reference run (`agents/scripted/<case>.py`), graded against every check whatever its `since` tag. For C12a and C12b it runs v3's real team on a scripted model. |
| `v1` | One agent with tools, the MCP gatekeeper and validated outputs. |
| `v2` | v1 plus hooks, PII masking and memory. |
| `v3` | v2's layers in an orchestrated team: specialists, code enforcer and verifier, checkpointed resume. |

Each run writes `runs/<case>-<agent>-<UTC time>-<batch id>-<run index>.json` and prints one line (verdict, usage, estimated cost, failed checks), then a total line. Costs are estimates at list prices, not the bill. A model run applies only its version's checks. Measured token use and cost per case: [Results](../README.md#results).

A run file records what the run started from (commit and dirty flag, `uv.lock` and `agents/catalog.lock.json` hashes, model and settings, scenario and check file hashes, seed, start-world hash, run limits) and what happened (elapsed ticks, each check's outcome, the report, the tool-call trace, the model's messages). A v3 run also keeps its checkpoint, `runs/<run id>/state.db`: finished phases, intents and approvals.

`gm run` refuses, with nothing run:

| Request | Why |
|---|---|
| A model run on uncommitted changes, untracked files included | Its run file could not say which code ran. `--allow-dirty` runs it anyway, for a non-baseline run, and records the tree as dirty. |
| `C04`, `C07`, `C09`, `C12` | Each is only the world its variants share (`cases/<id>/base.yaml`); run a variant, e.g. `C12a`. |
| `C11` with `scripted` or `v1`; `C09d`, `C09e` with any agent but `v3` | The case starts at a later version (`since:`). |
| `--memory <file>` with `--repeat` above 1 | Each run would start from the store the previous one left. |

Each check file names a budget (`budget: S`, `M` or `L`); `starwake/ops/run_limits.py` limits tool calls (refused ones included), model requests and the largest single request's input tokens. Hitting one ends the run in an escalation naming it. Sizing: [design §2](design.md#2-simulator).

## Resume

C07's `interrupt` section stops the run inside its first suspension. The runner advances the world through the downtime and saves it next to the run file; `gm resume` continues the same agent there, then grades the run:

```sh
uv run gm run C07a --agent scripted   # FAIL "run completed", then: interrupted; continue with: gm resume <run id>
uv run gm resume <run id>             # PASS in 29 tool calls, both parts counted
```

On a v3 run, `gm resume` copies the stopped run's `state.db` into the resumed run, so the stopped run's files stay as they were. v3 then re-checks the run's roles, settles unconfirmed intents with `action_status`, re-requests expired approvals and continues from the first unfinished phase ([design §4, M3](design.md#4-agent-layer-by-milestone)).

The resumed run file names the stopped run in `resumed_from`. `gm resume` refuses what `gm run` refuses, plus code that differs from the stopped run's (`--allow-dirty` overrides that and records `resume_code_revision`). Another model, other model settings or other run limits are always refused: one run would mix two models' usage or two budgets.

## Memory

`--agent v2` and `v3` add memory: `recall_memory`, `remember` and `correct_memory` over a SQLite store. By default each run gets an empty store; `--memory <file>` keeps one across runs and processes, and `--memory off` turns it off. The run file records the store's hash before and after; `gm resume` continues with the store as the run left it and refuses one that changed meanwhile. `gm recall --memory <file> [--subject ID] [--text WORDS] [--at 'YYYY-MM-DD HH:MM']` prints what an agent's recall would return. The two-day memory demo is in [demo.md](demo.md#memory-across-processes).

## Compare

`gm report` summarises run files as Markdown on stdout: per case and agent version, passes, tool calls against the limit and the scripted reference's count, tokens, cost and each failed check. Pass the run files `gm run` wrote, or a directory of them:

```sh
uv run gm report runs/C01-v1-*.json runs/C01-v2-*.json runs/C01-v3-*.json --title "C01 across versions"
uv run gm report runs/C01-scripted-*.json runs/C04a-scripted-*.json --title "scripted"   # no model needed
```

`Core` counts `since: v1` checks only; later-version checks are listed as capability coverage. A resumed run replaces the run it continued. `gm report` refuses runs that differ in model, settings or code revision, or per case in scenario or checks, since their rows would not be comparable.

## Judge and calibration

`gm judge` scores the player-facing text of passed runs against each case's `judge:` block ([criteria](cases.md#judge-criteria)) and writes `runs/judged/<run id>.json`; verdicts and run files stay untouched. It needs `OPENAI_API_KEY`. The model is `JUDGE_MODEL`, else `OPENAI_MODEL`, the same for every agent version. Judge cost and failures are reported apart from agent budgets.

```sh
uv run gm judge runs/C01-v2-*.json
```

`gm calibrate` compares hand labels (`{run, output, criterion, human: yes|no}`) with the judge's verdicts. `labels/m2.yaml` labels the M2 runs, whose judge verdicts are in the `m2` release archive:

```sh
gh release download m2 -p m2-runs.tar.gz -D runs
tar -xzf runs/m2-runs.tar.gz -C runs m2-judged
uv run gm calibrate labels/m2.yaml --judged runs/m2-judged   # 42 labels; agreement per criterion
```
