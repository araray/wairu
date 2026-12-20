"""Small stdio server for exercising Wairu's LSP contracts without an SDK."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def receive():
    first = sys.stdin.buffer.readline()
    if not first:
        return None
    size = int(first.split(b":", 1)[1])
    while sys.stdin.buffer.readline() != b"\r\n":
        pass
    return json.loads(sys.stdin.buffer.read(size))


def send(**message):
    payload = json.dumps({"jsonrpc": "2.0", **message}).encode()
    sys.stdout.buffer.write(f"Content-Length: {len(payload)}\r\n\r\n".encode() + payload)
    sys.stdout.buffer.flush()


def start_worker():
    code = """
import os
import time
from pathlib import Path

Path("worker.pid").write_text(str(os.getpid()))
time.sleep(45)
"""
    subprocess.Popen([sys._base_executable, "-B", "-c", code], stdin=subprocess.DEVNULL)
    Path("server.pid").write_text(str(os.getpid()))


def wait_for_gate(name):
    deadline = time.monotonic() + 30
    while not Path(name).exists() and time.monotonic() < deadline:
        time.sleep(0.025)


mode = sys.argv[1]
encoding = "utf-32" if mode.endswith("utf-32") else "utf-8"
version = 0
document = None
related = {}
while (message := receive()) is not None:
    method, params = message["method"], message.get("params", {})
    if method == "initialize":
        if mode.startswith("tree"):
            start_worker()
        assert Path.cwd().resolve().as_uri() == params["rootUri"]
        assert encoding in params["capabilities"]["general"]["positionEncodings"]
        assert params["capabilities"]["workspace"]["applyEdit"] is False
        caps = {
            "positionEncoding": encoding, "textDocumentSync": {"openClose": True},
            "definitionProvider": True, "referencesProvider": True, "implementationProvider": True,
            "hoverProvider": True, "documentSymbolProvider": True,
        }
        if mode == "pull":
            caps["diagnosticProvider"] = {"identifier": "fixture"}
        if mode == "unsupported":
            caps["definitionProvider"] = False
        if mode.startswith("symbol"):
            caps["workspaceSymbolProvider"] = True
        result = {"capabilities": caps}
    elif method == "initialized":
        continue
    elif method == "workspace/symbol":
        assert mode.startswith("symbol") and document is None
        if mode == "symbol-hang":
            time.sleep(60)
        name = params["query"]
        result = []
        for relative in ("outside.py", "src/hidden.py", "src/stale.py", "src/alias.py", "src/z_def.py"):
            path = Path.cwd() / relative
            if not path.exists():
                continue
            text = path.read_text().splitlines()[0]
            if name not in text:
                continue
            prefix = text[:text.index(name)]
            offset = len(prefix.encode()) if encoding == "utf-8" else len(prefix)
            location = {"uri": path.as_uri(), "range": {
                "start": {"line": 0, "character": offset},
                "end": {"line": 0, "character": offset + len(name)},
            }}
            result.append({"name": "package." + name, "kind": 13, "location": location})
        if result:
            result.append(result[-1])
    elif method == "textDocument/didOpen":
        opened = params["textDocument"]
        assert opened["version"] > version
        version = opened["version"]
        related_names = ("target.py", "definition.py") if mode == "related-redirect" else ("target.py",)
        if mode.startswith("related") and opened["uri"] in {(Path.cwd() / name).as_uri() for name in related_names}:
            assert opened["uri"] not in related
            related[opened["uri"]] = opened["text"]
            continue
        assert document is None
        document = opened
        uri, line = document["uri"], document["text"].splitlines()[0]
        start = (4 if encoding == "utf-8" else 1) if line.startswith("😀") else 0
        extent = {"start": {"line": 0, "character": start},
                  "end": {"line": 0, "character": start + 5}}
        diagnostic = {"message": line, "severity": 2, "range": extent}
        if mode == "push":
            for stale in ({}, {"version": version - 1}):
                send(method="textDocument/publishDiagnostics",
                     params={"uri": uri, "diagnostics": [], **stale})
            send(method="textDocument/publishDiagnostics",
                 params={"uri": uri, "version": version, "diagnostics": [diagnostic]})
        continue
    elif method == "textDocument/didClose":
        if params["textDocument"]["uri"] in related:
            del related[params["textDocument"]["uri"]]
            continue
        assert params["textDocument"]["uri"] == uri
        document = None
        continue
    elif method == "shutdown":
        assert document is None and not related
        if mode == "tree-close":
            Path("shutdown-requested").touch()
            wait_for_gate("finish-shutdown")
        result = None
    elif method == "exit":
        break
    else:
        assert document is not None and params["textDocument"]["uri"] == uri
        if mode == "hang":
            time.sleep(60)
        if mode.startswith("tree"):
            wait_for_gate("finish-query")
        if mode.startswith("related"):
            assert method in {"textDocument/definition", "textDocument/implementation", "textDocument/references"}
            intermediate = Path.cwd() / "target.py"
            redirected = mode == "related-redirect" and intermediate.as_uri() in related
            target = Path.cwd() / "definition.py" if redirected else intermediate
            target_uri = target.as_uri()
            contents = related.get(target_uri) if mode in {"related", "related-redirect"} else None
            contents = contents or target.read_text()
            row, = [i for i, text in enumerate(contents.splitlines()) if text.startswith("def answer")]
            bounds = {"start": {"line": row, "character": 4}, "end": {"line": row, "character": 10}}
            send(id=message["id"], result=[
                {"targetUri": target_uri, "targetRange": bounds, "targetSelectionRange": bounds},
                {"uri": (Path.cwd().parent / "outside.py").as_uri(), "range": bounds},
            ])
            continue
        if mode == "definition-only" and method == "textDocument/definition":
            assert params["position"] == {"line": 0, "character": 9}
            path = Path.cwd() / "src/z_def.py"
            name = "analyzePacket"
            text = path.read_text().splitlines()[0]
            offset = len(text[:text.index(name)].encode())
            send(id=message["id"], result={"uri": path.as_uri(), "range": {
                "start": {"line": 0, "character": offset},
                "end": {"line": 0, "character": offset + len(name)},
            }})
            continue
        if method in {"textDocument/definition", "textDocument/references",
                      "textDocument/implementation", "textDocument/hover"}:
            assert params["position"] == extent["start"]
        location = {"uri": uri, "range": extent}
        if method in {"textDocument/definition", "textDocument/implementation"}:
            send(id="edit", method="workspace/applyEdit", params={"edit": {"changes": {
                uri: [{"range": extent, "newText": "unexpected"}],
            }}})
            edit_reply = receive()
            assert edit_reply["id"] == "edit" and edit_reply["result"]["applied"] is False
            result = [{"targetUri": uri, "targetRange": extent, "targetSelectionRange": extent},
                      {"uri": (Path.cwd().parent / "foreign.py").as_uri(), "range": extent}]
        elif method == "textDocument/references":
            assert params["context"]["includeDeclaration"]
            result = [location, location]
        elif method == "textDocument/hover":
            result = {"contents": {"kind": "markdown", "value": line}, "range": extent}
        elif method == "textDocument/documentSymbol":
            symbol = {"name": "value", "kind": 13, "range": extent, "selectionRange": extent}
            result = [{**symbol, "children": [{**symbol, "name": "child"}]}]
        elif method == "textDocument/diagnostic":
            assert params["identifier"] == "fixture"
            result = {"kind": "full", "items": [diagnostic]}
        else:
            raise AssertionError(method)
    send(id=message["id"], result=result)
