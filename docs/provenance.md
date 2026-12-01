# Starwake GM: provenance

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
| `agents/storage/memory.py` | `meridian/memory.py` | SQLite memory records with a deletion log, add, update, delete, search and seed. Added: `snapshot()` hashes the contents for run files, `add` allocates the id and inserts under one write lock, and `search` filters by time. |
| `agents/gatekeeper.py`, `agents/catalog.lock.json` | `sessions/course-02-agentic-ai/03-mcp-integration/starter/gateway.py`, `catalog.lock.json` | The three hooks (`screen`, the course's `approve_tool`; `check_call`; `after_call`) and a lockfile of reviewed tool hashes. Added: the hash covers the whole definition the model is sent (name, description, parameter schema), where the course pins descriptions only, and the lockfile pins reviewed scopes ([design §3](design.md#3-tools-and-mcp-server)). |

v3 adapts no course code. It follows the patterns of session 7 (specialists, a remediation agent that rolls back a change under approval, a reviewer that checks the real state and re-tasks once) and session 8 (on resume, trust what the systems ran under each idempotency key over the checkpoint's status, and re-check reused approvals), implemented anew in `agents/team/` and `agents/storage/checkpoint.py`.
