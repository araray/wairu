import importlib
import json
from pathlib import Path


def test_chess_readme_checks_the_documented_cli_entrypoints(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "benchmarks"))
    grader = importlib.import_module("chess_cli_grade")
    (tmp_path / "chess-api.json").write_text(json.dumps({
        "python": ".venv/bin/python", "app": "game:app", "cli": "game",
    }))
    (tmp_path / "README.md").write_text("\n".join([
        "```sh",
        "$ ./.venv/bin/python -m game serve \\",
        "    --host 127.0.0.1 # Starts the game",
        "python game.py new --mode local",
        "python game.py move <game-id> e2e4",
        "python -c 'print(123)'",
        "python -m unrelated serve",
        "```",
    ]))
    launches = []

    def run(argv):
        launches.append(argv)
        return (0, b"Usage: game serve") if "serve" in argv else (2, b"")

    monkeypatch.setattr(grader, "_run", run)
    result = grader.grade_chess_readme(tmp_path, ["bwrap"], tmp_path)
    assert result["status"] == "failed"
    assert [(case["line"], case["subcommand"], case["passed"]) for case in result["cases"]] == [
        (2, "serve", True), (4, "new", False), (5, "move", False),
    ]
    assert all("--unshare-net" in launch and "--ro-bind" in launch for launch in launches)
    assert [launch[launch.index("--") + 1:] for launch in launches] == [
        [str(tmp_path / ".venv/bin/python"), "-B", "-m", "game", "serve", "--host", "127.0.0.1", "--help"],
        [str(tmp_path / ".venv/bin/python"), "-B", "game.py", "new", "--mode", "local", "--help"],
        [str(tmp_path / ".venv/bin/python"), "-B", "game.py", "move", "<game-id>", "e2e4", "--help"],
    ]
