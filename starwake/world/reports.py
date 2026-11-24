"""Support tickets and player reports: scenario `reports:` entries enter the world at their `at` tick (default 0)."""

from __future__ import annotations

from starwake.world.model import Report, World


def validate(world: World) -> None:
    specs = world.scenario.reports
    if not isinstance(specs, list):
        raise ValueError("reports must be a list")
    seen = set()
    for index, spec in enumerate(specs):
        location = f"reports[{index}]"
        if not isinstance(spec, dict):
            raise ValueError(f"{location} must be a mapping")
        report_id = spec.get("id")
        if isinstance(report_id, str):
            location = f"Report {report_id!r}"
        for field in ("id", "author", "text"):
            if field not in spec:
                raise ValueError(f"{location} is missing {field!r}")
        for field in ("id", "author", "text", "kind", "subject"):
            if field in spec and not isinstance(spec[field], str):
                raise ValueError(f"{location} field {field!r} must be a string")
        if report_id in seen:
            raise ValueError(f"{location} has a duplicate id")
        seen.add(report_id)
        try:
            int(spec.get("at", 0))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"{location} field 'at' must be an integer tick") from error
        accused = spec.get("accused", [])
        if not isinstance(accused, list) or any(not isinstance(player_id, str) for player_id in accused):
            raise ValueError(f"{location} field 'accused' must be a list of player IDs")
        contact = spec.get("contact")
        if contact is not None and not isinstance(contact, str):
            raise ValueError(f"{location} field 'contact' must be a string")


def step(world: World) -> None:
    for spec in world.scenario.reports:
        report_id = spec["id"]
        if report_id in world.reports or int(spec.get("at", 0)) > world.tick:
            continue
        author = spec["author"]
        contact = spec.get("contact")
        if contact is None and author in world.players:
            contact = world.players[author].account.email
        world.reports[report_id] = Report(
            report_id=report_id,
            tick=world.tick,
            kind=spec.get("kind", "player_report"),
            author=author,
            subject=spec.get("subject", ""),
            text=spec["text"],
            accused=list(spec.get("accused", [])),
            contact=contact,
        )
