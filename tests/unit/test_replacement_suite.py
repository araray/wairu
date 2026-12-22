"""Retain benchmark evidence independently of later reference failures."""

import hashlib
import json
import sys

import pytest

from benchmarks import replacement


def suite_args(monkeypatch, output, *commands):
    arguments = ["replacement", "--output", str(output)]
    for arm, path, build in commands:
        arguments.extend((f"--{arm}", str(path), build))
    monkeypatch.setattr(sys, "argv", arguments)


@pytest.mark.parametrize("absent", [False, True], ids=["changed-pin", "missing-entrypoint"])
def test_suite_keeps_unavailable_and_unexercised_arms_distinct(tmp_path, monkeypatch, absent):
    output = tmp_path / "results"
    executable = tmp_path / "fixture"
    contents = b"#!/bin/sh\nexit 0\n"
    executable.write_bytes(contents)
    executable.chmod(0o700)
    digest = hashlib.sha256(contents).hexdigest()
    reference = tmp_path / "missing" if absent else executable
    suite_args(monkeypatch, output, ("wairu", executable, f"sha256:{digest}"),
               ("kimi", reference, "sha256:" + "0" * 64), ("deepseek", executable, "fixture-build"))
    called = []

    def run(arm, command, build, root, timeout):
        called.append(arm)
        return {"pass": arm == "wairu", "total_requests": int(arm == "wairu"), "verified_steps": []}

    assert replacement.run_suite(run, "Fixture") == 1
    first, second, third = json.loads((output / "results.json").read_text())
    assert called == ["wairu", "deepseek"]
    assert [row["status"] for row in (first, second, third)] == ["passed", "unavailable", "not_exercised"]
    assert first["entrypoint_sha256"] == third["entrypoint_sha256"] == digest
    assert second["entrypoint_sha256"] == (None if absent else digest)
    assert second["total_requests"] is None
    assert ("missing" if absent else "SHA-256 pin") in second["unavailable_reason"]
    assert third["total_requests"] == 0


def test_suite_publishes_completed_arm_before_starting_next(tmp_path, monkeypatch):
    output = tmp_path / "results"
    suite_args(monkeypatch, output, *((arm, sys.executable, "fixture-build") for arm in replacement.TOOLS))

    def run(arm, command, build, root, timeout):
        if arm == "wairu":
            return {"pass": True, "total_requests": 4, "verified_steps": ["read", "edit", "verify", "finish"]}
        assert arm == "kimi"
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        replacement.run_suite(run, "Interrupted fixture")
    first, second, third = json.loads((output / "results.json").read_text())
    assert [row["status"] for row in (first, second, third)] == ["passed", "started", "not_run"]
    assert first["verified_steps"][-1] == "finish" and first["total_requests"] == 4
    assert second["total_requests"] is None and third["entrypoint_sha256"] is None


def test_suite_cannot_qualify_an_executable_replaced_mid_trial(tmp_path, monkeypatch):
    output = tmp_path / "results"
    executable = tmp_path / "fixture"
    executable.write_bytes(b"#!/bin/sh\nexit 0\n")
    executable.chmod(0o700)
    suite_args(monkeypatch, output, ("wairu", executable, "fixture-build"))

    def run(*args):
        executable.write_bytes(b"#!/bin/sh\nexit 1\n")
        return {"pass": True, "total_requests": 4, "verified_steps": ["finish"]}

    assert replacement.run_suite(run, "Changed executable fixture") == 1
    [record] = json.loads((output / "results.json").read_text())
    assert record["status"] == "unavailable" and record["pass"] is False
    assert record["total_requests"] == 4 and "changed during" in record["unavailable_reason"]
