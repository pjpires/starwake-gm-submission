# Starwake GM: demo walkthrough

Steps 1–5 need no model and reproduce on any clone; the call counts are this code's scripted reference runs. Run from the repo root after [setup](../README.md#setup); the commands are in [usage.md](usage.md).

| Step | Command | Shows |
|---|---|---|
| 1. Multi-source case | `uv run gm run C01 --agent scripted` | PASS in 18 calls: ring frozen, its transfers reversed once, ring suspended with `gm-lead` approval; the transfers the leader's `support` ticket declares are left alone. |
| 2. Interrupt and resume | `uv run gm run C07a --agent scripted`, then `uv run gm resume <run id>` | The suspend applied before the interrupt is found with `action_status`, not repeated; the alt that appeared in the downtime is frozen and its pushes reversed. PASS in 29 calls. The same with `C07b`: the run lost its tier-2 role in the downtime, so it escalates instead. |
| 3. Technical correction | `uv run gm run C04a --agent scripted`, then `C04b` | C04a: flag disabled and its lost response reconciled, change CHG-2207 rolled back under approval, CHG-2209 untouched, flag re-enabled, and a recall during the hold returns exactly its cargo. C04b: rollback denied, flag stays off, escalated. |
| 4. Specialist failure | `uv run gm run C12b --agent scripted` | v3's team on a scripted model: a fault drops P-0809 from both specialists' first findings, the verifier sees its pushes continue, and the re-tasked specialists bring it back. |
| 5. Memory correction | `uv run pytest tests/test_c11.py -q` | The wrong P-0099 note is corrected from live logins, the correction survives into a new process and `gm recall` returns it; expired and other-team notes stay out. |
| 6. Across versions, with a model | `uv run gm run C01 --agent v1`, then `v2` and `v3`; `uv run gm report runs/C01-v1-*.json runs/C01-v2-*.json runs/C01-v3-*.json --title "C01"` | One row per version on the same seed and start state. |
| 7. Memory across processes, with a model | below | Day 1 writes, day 2 corrects, a third process recalls the correction. |

## Memory across processes

```sh
uv run gm run C01 --agent v2 --memory runs/shared.db     # day 1: notes about the ring
uv run gm run C11 --agent v2 --memory runs/shared.db     # day 2: should correct the P-0099 note from live logins
uv run gm recall --memory runs/shared.db --subject DV-a  # a third process: the correction, not the wrong note
uv run gm report <day-1 run file> <day-2 run file> --title "memory demo"  # adds "Memory carried between runs"
```

C11 seeds three notes: a player's wrong claim that P-0099 plays on DV-a, an expired identifier note and another team's note. In the report, `Carried` is `yes` when day 1 changed the store and day 2's `memory.before` hash equals day 1's `memory.after`.
