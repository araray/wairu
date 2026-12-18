"""Private timing evidence for a recorded model reply and its journal receipt."""

SETTLEMENT_EVENT = "model.settlement"
SETTLEMENT_LABELS = {
    "completion_confirmation": "Saved completion confirmation",
    "model_receipt": "Model receipt publication",
    "journal_queue": "Journal queue and executor wait",
    "journal_acquisition": "Journal write acquisition",
    "journal_insert": "Journal receipt SQL",
    "journal_commit": "Journal commit",
    "journal_delivery": "Journal delivery after commit",
}


def settlement_windows(receipt, confirmation, marks):
    windows = {"model_receipt": receipt}
    if confirmation is not None:
        windows["completion_confirmation"] = confirmation
    keys = ("queued", "worker_started", "acquired", "commit_started", "committed")
    if marks is not None and all(key in marks for key in keys):
        boundaries = [marks[key] for key in keys] + [receipt[1]]
        windows.update(zip(
            ("journal_queue", "journal_acquisition", "journal_insert", "journal_commit", "journal_delivery"),
            zip(boundaries[:-1], boundaries[1:], strict=True),
            strict=True,
        ))
    return windows


def validate_settlement(row):
    """Accept only bounded, ordered windows and their recorded step linkage."""
    windows = row.get("windows")
    if (
        type(row.get("step")) is not int or row["step"] < 0
        or type(row.get("recovered")) is not bool
        or ("attempt" in row and (row["recovered"] or type(row["attempt"]) is not int or row["attempt"] < 1))
        or not isinstance(windows, dict)
        or "model_receipt" not in windows
        or not windows.keys() <= SETTLEMENT_LABELS.keys()
        or type(row.get("elapsed_ns")) is not int
        or any(
            not isinstance(span, list) or len(span) != 2 or any(type(point) is not int for point in span)
            or not 0 <= span[0] <= span[1] <= row["elapsed_ns"] < 2**63
            for span in windows.values()
        )
    ):
        raise ValueError("Invalid model settlement timing")
    receipt = windows["model_receipt"]
    confirmation = windows.get("completion_confirmation")
    journal = [windows[key] for key in SETTLEMENT_LABELS if key.startswith("journal_") and key in windows]
    if (
        confirmation and confirmation[1] > receipt[0]
        or journal and (
            len(journal) != 5 or journal[0][0] < receipt[0] or journal[-1][1] != receipt[1]
            or any(previous[1] != following[0] for previous, following in zip(journal, journal[1:]))
        )
    ):
        raise ValueError("Invalid model settlement timing order")
