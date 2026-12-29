"""Pure, one-run projection. Unknown usage is never zero-filled."""


def summarize(snapshot: dict) -> dict:
    events = snapshot["events"]
    terminal = next((r for r in events if r["kind"] == "run_finished"), {})
    starts = {}
    calls = []
    turns = []
    prev = 0
    for row in events:
        kind = row["kind"]
        key = (row["turn"], row["index"])
        if kind in ("model_started", "tool_started"):
            starts[key] = row["ms"]
        if kind in ("model_finished", "tool_finished", "tool_blocked"):
            start = starts.pop(key, None)
            ms = row["ms"] - start if start is not None and snapshot["complete"] else None
            if kind == "model_finished":
                now = row["tokens"]
                diff = None
                if (
                    snapshot["complete"]
                    and row["turn"] == len(turns) + 1
                    and prev is not None
                    and now is not None
                    and now >= prev
                ):
                    diff = now - prev
                turns.append(
                    dict(turn=row["turn"], ms=ms, tokens=diff, total=now, outcome=row["outcome"])
                )
                prev = now
            else:
                calls.append(
                    dict(
                        turn=row["turn"],
                        index=row["index"],
                        tool=row["tool"],
                        outcome=row["outcome"],
                        ms=ms,
                        blocked=kind == "tool_blocked",
                    )
                )
    return {k: v for k, v in snapshot.items() if k != "events"} | dict(
        status=terminal.get("status", "unknown"),
        reason=terminal.get("outcome"),
        total_tokens=terminal.get("tokens"),
        duration_ms=terminal.get("ms"),
        turns=turns,
        calls=calls,
        events_seen=len(events),
        requested=sum(r["kind"] == "tool_requested" for r in events),
        started=sum(r["kind"] == "tool_started" for r in events),
        blocked=sum(r["kind"] == "tool_blocked" for r in events),
    )
