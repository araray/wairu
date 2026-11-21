"""Drive the installed council picker and the native Kimi and DeepSeek clients over loopback."""

import json
import os
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.mark.parametrize("with_role", [False, True])
def test_terminal_custom_council_routes_votes_and_reopens_the_split(tmp_path, with_role):
    if with_role and not hasattr(pytest.importorskip("grimoire").Grimoire, "bind_role"):
        pytest.skip("requires versioned Grimoire voting roles")
    pytest.importorskip("avui")
    pytest.importorskip("openai")
    pytest.importorskip("llmcore.routing.reservations")
    from tests.unit.test_avui_app import run_terminal_case

    calls = []

    class Provider(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            wire = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            east = self.path == "/east/v1/chat/completions"
            calls.append((self.path, wire))
            ballot = {
                "choice": "A" if east else "B",
                "rationale": "Use incremental changes.",
                "strongest_objection": "Reversal cost.",
                "verification": "Run tests.",
            }
            body = json.dumps(
                {
                    "id": "test-completion",
                    "object": "chat.completion",
                    "created": 1,
                    "model": wire["model"],
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {"role": "assistant", "content": json.dumps(ballot)},
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    cfg = tmp_path / "wairu.toml"
    cfg.write_text(
        '[llmcore]\ndefault_provider="aa-kimi"\ndefault_model="moonshot-v1-8k"\n'
        f'[storage.session]\ntype="json"\npath={json.dumps(str(tmp_path / "sessions"))}\n'
        '[storage.vector]\ntype=""\n[embedding]\nenabled=false\n'
        f'[providers.aa-kimi]\ntype="kimi"\nbase_url="{base}/east/v1"\n'
        'default_model="moonshot-v1-8k"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\n'
        f'[providers.ab-deep]\ntype="deepseek"\nbase_url="{base}/west/v1"\n'
        'default_model="deepseek-chat"\napi_key_env_var="WAIRU_TEST_LOCAL_KEY"\n'
    )
    env = {
        "HOME": str(tmp_path),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "PATH": os.environ["PATH"],
        "TERM": "xterm-256color",
        "LANG": "C.UTF-8",
        "WAIRU_TEST_LOCAL_KEY": "loopback-only",
        "HF_HUB_OFFLINE": "1",
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    if "PYTHONPATH" in os.environ:
        env["PYTHONPATH"] = os.environ["PYTHONPATH"]
    # Use the package's console entry point under the interpreter being qualified.
    exe = [sys.executable, "-c", "from wairu.cli.main import main; main()", "--config", str(cfg)]

    def cli(*args):
        result = subprocess.run(
            [*exe, *args],
            cwd=tmp_path,
            env=env,
            capture_output=True,
            check=True,
            text=True,
            timeout=30,
        )
        return json.loads(result.stdout)

    down = b"\x1b[B"

    def vote():
        assert calls == [] and cli("council", "list") == []
        return down + b"\r"

    try:
        budget = cli("budget", "create", "--usd", "1", "--max-output-tokens", "100")["budget_id"]
        run_terminal_case(
            [
                *exe,
                "run",
                "--tui-backend",
                "avui",
                "--engine",
                "lite",
                "--provider",
                "aa-kimi",
                "--model",
                "moonshot-v1-8k",
            ],
            env,
            [
                (b"Enter sends", b"/council\r"),
                (b"Build a custom roster", b"\r"),
                (b"Add voting seat", b"\r"),
                (b"aa-kimi", b"\r"),
                (b"model on", b"\r"),
                (b"Name the seat", b"reader\r"),
                (b"Add voting seat", down + b"\r"),
                (b"ab-deep", down + b"\r"),
                (b"model on", b"\r"),
                (b"Name the seat", b"critic\r"),
                *(
                    [
                        (b"Use this roster", b"\r"),
                        (b"Voting role", down + b"\r"),
                        (b"Independent review", down * 2 + b"\r"),
                        (b"Assign to reader", b"\r"),
                    ]
                    if with_role
                    else []
                ),
                (b"Use this roster", down * 3 + b"\r"),
                (b"enter question", b"\r"),
                (b"Decision question", b"Ship the parser?\r"),
                (b"brief", down + b"\r"),
                (b"option", b"A\r"),
                (b"brief", down * 2 + b"\r"),
                (b"option", b"B\r"),
                (b"brief", down * 4 + b"\r"),
                (b"budget ID", budget.encode() + b"\r"),
                (b"brief", down * 5 + b"\r"),
                (b"Start recorded vote", vote),
                (b"Recommendation", b"/quit\r"),
            ],
            cwd=tmp_path,
            dimensions=(24, 80),
            line_input=False,
        )
        [row] = cli("council", "list")
        memo = cli("council", "show", row["id"])
        assert memo["votes"] == {"A": 1, "B": 1} and memo["recommendation"] is None
        assert memo["roster_preview"]["one_attempt_total_nusd"] > 0
        assert [(s["configured_instance"], s["resolved"]) for s in memo["seats"]] == [
            ("aa-kimi", "kimi:moonshot-v1-8k"),
            ("ab-deep", "deepseek:deepseek-chat"),
        ]
        assert {(path, wire["model"]) for path, wire in calls} == {
            ("/east/v1/chat/completions", "moonshot-v1-8k"),
            ("/west/v1/chat/completions", "deepseek-chat"),
        }
        for _, wire in calls:
            if with_role:
                role = memo["voter_roles"]["reader"]
                assert role["id"] == "wairu/council/roles/skeptic"
                system = next(m["content"] for m in wire["messages"] if m["role"] == "system")
                assert (role["instructions"] in system) == (wire["model"] == "moonshot-v1-8k")
            brief = json.loads(wire["messages"][-1]["content"])
            assert brief["question"] == "Ship the parser?" and brief["options"] == ["A", "B"]
        balance = cli("budget", "show", budget, "--attempts")
        assert len(calls) == len(balance["attempts"]) == 2 and balance["held"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join()
