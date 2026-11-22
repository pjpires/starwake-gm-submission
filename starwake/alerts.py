"""Audit cargo and check for unusual transfer flows at the end of each tick."""

from __future__ import annotations

from statistics import median
from typing import Any

from starwake import transport
from starwake.model import Alert, Resources, World

MISMATCH = "cargo_mismatch"
INFLOW = "transfer_inflow_high"
OUTFLOW = "transfer_outflow_high"


def step(world: World) -> None:
    """Raise this tick's cargo mismatch and flow alerts."""
    _cargo_audit(world)
    _flows(world)


def _cargo_audit(world: World) -> None:
    # Production and traffic can change the totals every tick while the gaps stay the same.
    cargo = transport.cargo_gap(world)
    pending = transport.pending_gap(world)
    reference_mismatches = transport.mission_mismatches(world) + transport.reversal_mismatches(world)
    if cargo == pending == Resources() and not reference_mismatches:
        world.alerted_mismatch = None
        return
    signature = {
        "cargo": cargo.to_dict(),
        "pending": pending.to_dict(),
        "ledger": reference_mismatches,
    }
    if signature == world.alerted_mismatch:
        return
    world.alerted_mismatch = signature
    mismatches = transport.cargo_mismatches(world) + transport.ledger_mismatches(world)
    world.alerts.append(Alert(world.next_id("AL", 4), world.tick, MISMATCH, "economy", {"mismatches": mismatches}))


def _flows(world: World) -> None:
    window = world.rules.flow_window_ticks
    inflow = dict.fromkeys(world.players, 0)
    outflow = dict.fromkeys(world.players, 0)
    tx_in: dict[str, list[str]] = {pid: [] for pid in world.players}
    tx_out: dict[str, list[str]] = {pid: [] for pid in world.players}
    rows = world.ledger.rows
    rollbacks = {row.reverses: row.cargo for row in rows if row.kind == "rollback"}
    for row in rows:
        if row.kind != "transfer" or row.status not in ("settled", "rolled_back"):
            continue
        mission = world.missions.get(row.mission_id)
        if mission is None or mission.arrive <= world.tick - window:
            continue
        cargo = row.cargo
        if row.status == "rolled_back":
            returned = rollbacks.get(row.tx_id)
            if returned is None or not returned.covers(Resources()) or not cargo.covers(returned):
                continue
            cargo -= returned
        amount = cargo.total()
        if amount == 0:
            continue
        inflow[row.to_player] += amount
        outflow[row.from_player] += amount
        tx_in[row.to_player].append(row.tx_id)
        tx_out[row.from_player].append(row.tx_id)

    net = {pid: inflow[pid] - outflow[pid] for pid in world.players}
    baseline = median(abs(value) for value in net.values()) if net else 0
    threshold = world.rules.flow_alert_multiplier * max(baseline, world.rules.flow_baseline_floor)
    for pid, value in net.items():
        if value == 0 or abs(value) < threshold:
            continue
        rule, tx_ids = (INFLOW, tx_in[pid]) if value > 0 else (OUTFLOW, tx_out[pid])
        _open(
            world,
            rule,
            pid,
            {
                "window_ticks": window,
                "inflow": inflow[pid],
                "outflow": outflow[pid],
                "net": value,
                "median": baseline,
                "threshold": threshold,
                "tx_ids": tx_ids,
            },
        )


def _open(world: World, rule: str, subject: str, data: dict[str, Any]) -> None:
    if any(a.rule == rule and a.subject == subject and a.state == "open" for a in world.alerts):
        return
    world.alerts.append(Alert(world.next_id("AL", 4), world.tick, rule, subject, data))
