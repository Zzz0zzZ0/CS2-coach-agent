"""Resolve the live interval independently of event type or match outcome."""

PARSER_VERSION = "live-rounds-v1"
EVENT_FIELDS = ("kills", "grenades", "flash_blinds", "plants")


def match_windows(ends, starts, freezes, interruptions, boundary):
    previous = boundary
    windows = {}
    for number, end in enumerate(ends, 1):
        # The first round can start on the session boundary. A void round
        # between two scored ones invalidates its own start and freeze.
        lower = previous if number == 1 else previous + 1
        # An interrupted round can end on the exact tick of its replacement.
        lower = max((tick for tick in interruptions if lower <= tick < end), default=lower)
        start = max((tick for tick in starts if lower <= tick <= end), default=None)
        candidates = {tick for tick in freezes if (start if start is not None else lower) <= tick <= end}
        freeze = next(iter(candidates)) if len(candidates) == 1 else None
        if not candidates:
            status = "missing_freeze"
        elif len(candidates) > 1:
            status = "ambiguous_freeze"
        elif start is None:
            status = "freeze_only"
        else:
            status = "complete"
        windows[number] = dict(start_tick=start, freeze_end_tick=freeze, window_status=status)
        previous = end
    return windows


def partition_events(row):
    """Keep the complete excluded event for local audit without counting it twice."""
    start, freeze = row["start_tick"], row["freeze_end_tick"]
    excluded = []
    for kind in EVENT_FIELDS:
        live = []
        for event in row[kind]:
            tick = event.get("tick")
            if tick is None:
                reason = "missing_tick"
            elif start is not None and tick < start:
                reason = "before_start"
            elif freeze is None:
                reason = row["window_status"]
            elif tick < freeze:
                reason = "before_freeze_end"
            elif tick > row["end_tick"]:
                reason = "after_end"
            else:
                live.append(event)
                continue
            excluded.append(dict(kind=kind, reason=reason, event=event))
        row[kind] = live
    row["excluded_events"] = excluded
    first = min((k["tick"] for k in row["kills"]), default=None)
    for kill in row["kills"]:
        kill["is_first_kill"] = kill["tick"] == first
