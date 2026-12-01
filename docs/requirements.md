# Starwake GM: requirement-to-evidence mapping

Requirements from the project brief: minimum requirements, evaluation criteria and deliverables.

| Requirement | Evidence |
|---|---|
| End to end, from request to verified result, with selected context | C01, C06 (logins, ledger and `support` tickets); C03's per-request input limit; the first message holds only the trigger and the rulebook index |
| Controlled response to missing information, invalid output, a failed service | C05 (`support` down), C09a–C09e (malformed or invented output), C10 (scope refused), C08 (drifted tool), C04 (lost response) |
| Tools with clear contracts; a working MCP integration with selection of exposed capabilities | [design §3](design.md#3-tools-and-mcp-server); the `support` server; gatekeeper and lockfile; C08, C10; `tests/test_gatekeeper.py`, `tests/test_support_mcp.py` |
| Structured outputs validated in code before the next step | `ActionProposal`, `GMReport`, v3's contracts and `agents/team/contract_validator.py`; C09a–C09e |
| Memory with origin, validity, correction and isolation | C11 and its [v2] checks; `agents/memory_policy.py`; `tests/test_c11.py`, `tests/test_memory.py` |
| Orchestrator and at least two specialists, integrated results | v3 (`agents/team/`); C12a; `tests/test_v3_team.py` |
| Failure between specialists detected | C12b (`team_trace`); C09d, C09e |
| Act and confirm the consequence before concluding or repeating | v1's read-after-action validator; v3's verifier; `observe` and hold checks; C04's `action_status` after the lost response; `tests/test_v3_verifier.py` |
| Limits in code, data protected, approval where required | Executor tiers and approvals (C01; denials in C06, C04b); run limits; PII [v2] checks in C01 and C03; `tests/test_executor.py`, `tests/test_pii.py` |
| Improper action refused | C02 (injected "suspend" in player text); scripted unapproved tier-3 attempts ([cases](cases.md#improper-action-evidence)); `tests/test_hooks.py` |
| Persist and resume after an interruption, revalidating permissions and effects | C07a, C07b; `agents/storage/checkpoint.py`; `tests/test_v3_resume.py` |
| Technical corrections (M3) | C04a, C04b [v3]: remediation specialist; `tests/test_v3_remediation.py` |
| Synthetic data, local failures, keys only in `.env` | Seeded scenarios; `tools:` and `agent_faults:` injection; `.env.example`; gitleaks in CI |
| Baseline and versions compared on the same cases and start state; regressions and limits identified | [Comparison protocol](design.md#comparison-protocol); [Results](../README.md#results) |
| Runs from the README on a clean clone | [Setup](../README.md#setup), [demo walkthrough](demo.md) |
| Cases and results: inputs, expected and obtained; traces with version, model and limits | [`cases.md`](cases.md); `results/`; run files |
| Code, declared dependencies and lock, milestone versions | `pyproject.toml`, `uv.lock`; a Git tag per milestone |
| Declared AI assistance | [AI assistance](../README.md#ai-assistance) |
