"""Numeric Linux wait accounting shared by direct commands and job supervisors."""

from wairu.sessions.journal import format_elapsed_us

_COUNTERS = frozenset({
    "user_cpu_us", "system_cpu_us", "peak_child_rss_kib", "minor_faults", "major_faults",
    "block_inputs", "block_outputs", "voluntary_context_switches", "involuntary_context_switches",
})


def encode_resource_usage(usage):
    return {
        "basis": "waited_children",
        "user_cpu_us": round(usage.ru_utime * 1_000_000),
        "system_cpu_us": round(usage.ru_stime * 1_000_000),
        "peak_child_rss_kib": usage.ru_maxrss,
        "minor_faults": usage.ru_minflt,
        "major_faults": usage.ru_majflt,
        "block_inputs": usage.ru_inblock,
        "block_outputs": usage.ru_oublock,
        "voluntary_context_switches": usage.ru_nvcsw,
        "involuntary_context_switches": usage.ru_nivcsw,
    }


def valid_resource_usage(value):
    return (
        isinstance(value, dict) and value.keys() == _COUNTERS | {"basis"}
        and value["basis"] == "waited_children"
        and all(type(value[key]) is int and 0 <= value[key] < 2**63 for key in _COUNTERS)
        and value["peak_child_rss_kib"] > 0
    )


def recorded_shell_usage(body):
    result = body.get("result")
    usage = body.get("resource_usage")
    if (
        body.get("executed") is True and body.get("pending") is None
        and type(body.get("shell_completion")) is int
        and isinstance(result, dict) and result.get("tool_name") == "run_command"
        and result.get("success") is True and valid_resource_usage(usage)
    ):
        return {"resource_usage": usage}
    return {}


def format_resource_usage(usage):
    cpu = format_elapsed_us(usage["user_cpu_us"] + usage["system_cpu_us"])
    return f"CPU {cpu} · peak child RSS {usage['peak_child_rss_kib']:,} KiB"
