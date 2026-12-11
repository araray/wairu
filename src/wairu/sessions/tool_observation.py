"""Strict JSON object reading helpers and terminal previews for tool observations."""

import json


def unique_observation_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON property")
    return result


def format_observation_preview(observation):
    payload = json.dumps(observation, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

    def display(data):
        return data.decode("utf-8", errors="replace").encode("ascii", errors="backslashreplace").decode("ascii")

    if len(payload) <= 8192:
        return display(payload)
    return (f"{len(payload):,} bytes of JSON · full result retained on record\n\n"
            f"Opening excerpt\n{display(payload[:512])}\n\nClosing excerpt\n{display(payload[-512:])}")
