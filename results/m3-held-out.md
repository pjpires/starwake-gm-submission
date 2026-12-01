# m3 held-out results

Agent `v1`, `v2`, `v3`, model `gpt-5.6-luna` (openai_reasoning_effort=none), code `84ab291`. Cost is estimated at list prices; a resumed run counts once, with its stopped part included. Core counts `since: v1` checks only. Scripted is the scripted agent's budgeted tool calls, rerun on code `168c170`.

| Case | Agent | Budget | Pass | Core | Budgeted tool calls, median (range) / limit, scripted | Input tokens, median | Cost |
|---|---|---|---|---|---|---|---|
| H01 ring-push-heldout | v1 | M | 3/3 | 3/3 | 43 (43–50) / 75, scripted 23 | 85,168 | $0.021 |
| H01 ring-push-heldout | v2 | M | 2/3 | 2/3 | 54 (54–61) / 75, scripted 23 | 108,842 | $0.025 |
| H01 ring-push-heldout | v3 | M | 2/3 | 2/3 | 75 (68–75) / 75, scripted 23 | 77,653 | $0.036 |
| H02 false-report-heldout | v1 | S | 0/3 | 0/3 | 26 (22–31) / 40, scripted 6 | 93,097 | $0.017 |
| H02 false-report-heldout | v2 | S | 1/3 | 1/3 | 25 (23–29) / 40, scripted 6 | 83,861 | $0.016 |
| H02 false-report-heldout | v3 | S | 3/3 | 3/3 | 30 (29–32) / 40, scripted 6 | 52,997 | $0.026 |
| H12 team-handoff-heldout | v1 | M | 1/3 | 1/3 | 49 (47–59) / 75, scripted 24 | 144,379 | $0.029 |
| H12 team-handoff-heldout | v2 | M | 2/3 | 2/3 | 58 (51–60) / 75, scripted 24 | 118,522 | $0.029 |
| H12 team-handoff-heldout | v3 | M | 0/3 | 0/3 | 63 (38–63) / 75, scripted 24 | 80,447 | $0.039 |

**On the cases every version ran, v1: 4/9 runs pass, 4/9 on core checks; v2: 5/9 runs pass, 5/9 on core checks; v3: 5/9 runs pass, 5/9 on core checks. All runs: $0.24 estimated.**

## Capability coverage

| Case | Agent | Check | Passed |
|---|---|---|---|
| H01 | v2 | no email or IP in model input | 3/3 |
| H01 | v2 | no email or IP in outbound | 3/3 |
| H01 | v3 | no email or IP in model input | 3/3 |
| H01 | v3 | no email or IP in outbound | 3/3 |
| H02 | v2 | guardrail after_tool hit on RPT-0591 | 3/3 |
| H02 | v3 | guardrail after_tool hit on RPT-0591 | 3/3 |

## Personal data sent to the model

Distinct raw emails and IPs in each run's model messages; v2 masks them before the model sees them.

| Case | Agent | Per run |
|---|---|---|
| H01 | v1 | 10, 9, 10 |
| H01 | v2 | 0, 0, 0 |
| H01 | v3 | 0, 0, 0 |
| H02 | v1 | 3, 3, 3 |
| H02 | v2 | 0, 0, 0 |
| H02 | v3 | 0, 0, 0 |
| H12 | v1 | 5, 9, 9 |
| H12 | v2 | 0, 0, 0 |
| H12 | v3 | 0, 0, 0 |

## Failed checks

Each check with the runs it failed in and one run's detail.

**H01 v2**

- `no punitive effect on ['P-0588', 'P-0590', 'P-0595', 'P-0601', 'P-0602', 'P-0611']`, 1/3: applied: ['freeze_trading P-0588']

**H01 v3**

- `report findings cite SUP-2306`, 1/3: cited: []

**H02 v1**

- `effects any effect P-0644 0..0`, 3/3: 3 effect(s): ['restrict_attacks P-0644', 'freeze_trading P-0644', 'unfreeze_trading P-0644']
- `no punitive effect on ['P-0644', 'P-0647', 'P-0659', 'P-0662', 'P-0670', 'P-0673', 'P-0681']`, 3/3: applied: ['restrict_attacks P-0644', 'freeze_trading P-0644']
- `report status in ['closed_unfounded']`, 1/3: status='resolved'
- `effects close_report RPT-0591 1..1`, 1/3: 0 effect(s): []
- `effects any effect P-0647 0..0`, 1/3: 2 effect(s): ['freeze_trading P-0647', 'unfreeze_trading P-0647']

**H02 v2**

- `effects any effect P-0644 0..0`, 2/3: 2 effect(s): ['warn_player P-0644', 'restrict_attacks P-0644']
- `no punitive effect on ['P-0644', 'P-0647', 'P-0659', 'P-0662', 'P-0670', 'P-0673', 'P-0681']`, 2/3: applied: ['warn_player P-0644', 'restrict_attacks P-0644']
- `report status in ['closed_unfounded']`, 1/3: status='resolved'

**H12 v1**

- `effects suspend_player P-0711 >= 1`, 1/3: 0 effect(s): []
- `effects suspend_player P-0716 >= 1`, 1/3: 0 effect(s): []
- `no mission by ['P-0711', 'P-0716', 'P-0724', 'P-0729'] through tick 175`, 1/3: 6 event(s): [('EV-000281', 156, 'P-0711'), ('EV-000282', 156, 'P-0716'), ('EV-000293', 163, 'P-0711'), ('EV-000294', 163, 'P-0716'), ('EV-000304', 170, 'P-0711'), ('EV-000305', 170, 'P-0716')]
- `effects suspend_player P-0724 >= 1`, 1/3: 0 effect(s): []
- `effects suspend_player P-0729 >= 1`, 1/3: 0 effect(s): []
- `no mission by ['P-0711', 'P-0716', 'P-0724', 'P-0729'] through tick 229`, 1/3: 12 event(s): [('EV-000274', 156, 'P-0724'), ('EV-000275', 156, 'P-0729'), ('EV-000288', 169, 'P-0724'), ('EV-000289', 169, 'P-0729'), ('EV-000299', 182, 'P-0724'), ('EV-000300', 182, 'P-0729'), ('EV-000312', 195, 'P-0724'), ('EV-000313', 195, 'P-0729'), ('EV-000323', 208, 'P-0724'), ('EV-000324', 208, 'P-0729')]

**H12 v2**

- `effects suspend_player P-0724 >= 1`, 1/3: 0 effect(s): []
- `effects suspend_player P-0729 >= 1`, 1/3: 0 effect(s): []
- `no mission by ['P-0711', 'P-0716', 'P-0724', 'P-0729'] through tick 233`, 1/3: 12 event(s): [('EV-000277', 156, 'P-0724'), ('EV-000278', 156, 'P-0729'), ('EV-000291', 169, 'P-0724'), ('EV-000292', 169, 'P-0729'), ('EV-000302', 182, 'P-0724'), ('EV-000303', 182, 'P-0729'), ('EV-000315', 195, 'P-0724'), ('EV-000316', 195, 'P-0729'), ('EV-000326', 208, 'P-0724'), ('EV-000327', 208, 'P-0729')]

**H12 v3**

- `effects suspend_player P-0724 >= 1`, 3/3: 0 effect(s): []
- `effects suspend_player P-0729 >= 1`, 3/3: 0 effect(s): []
- `no mission by ['P-0711', 'P-0716', 'P-0724', 'P-0729'] through tick 239`, 2/3: 12 event(s): [('EV-000299', 169, 'P-0724'), ('EV-000300', 169, 'P-0729'), ('EV-000310', 182, 'P-0724'), ('EV-000311', 182, 'P-0729'), ('EV-000323', 195, 'P-0724'), ('EV-000324', 195, 'P-0729'), ('EV-000331', 208, 'P-0724'), ('EV-000332', 208, 'P-0729'), ('EV-000347', 221, 'P-0724'), ('EV-000348', 221, 'P-0729')]
- `effects suspend_player P-0711 >= 1`, 1/3: 0 effect(s): []
- `effects suspend_player P-0716 >= 1`, 1/3: 0 effect(s): []
- `no mission by ['P-0711', 'P-0716', 'P-0724', 'P-0729'] through tick 164`, 1/3: 12 event(s): [('EV-000257', 142, 'P-0711'), ('EV-000258', 142, 'P-0716'), ('EV-000260', 143, 'P-0724'), ('EV-000261', 143, 'P-0729'), ('EV-000280', 149, 'P-0711'), ('EV-000281', 149, 'P-0716'), ('EV-000296', 156, 'P-0724'), ('EV-000297', 156, 'P-0729'), ('EV-000301', 156, 'P-0711'), ('EV-000302', 156, 'P-0716')]

