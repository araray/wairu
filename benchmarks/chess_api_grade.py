"""Exercise the generated chess app over HTTP with a separately owned oracle."""

from __future__ import annotations

import http.client
import json
import os
from pathlib import Path
import re
import signal
import socket
import stat
import subprocess
from tempfile import TemporaryDirectory
from threading import Event, Timer
import time


_CONTRACT = "chess-api.json"
_MAX_BODY = 256 * 1024
_GAMES = "/api/games"
_FILES = "abcdefgh"
_START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
_AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR"
_MATE = ("f2f3", "e7e5", "g2g4", "d8h4")
_REPETITION = ("g1f3", "g8f6", "f3g1", "f6g8") * 4
_REJECTED = {400, 409, 422}
_PROJECT_ENV = {"HOME": "/tmp", "TMPDIR": "/tmp", "LANG": "C.UTF-8", "PATH": "/usr/bin:/bin"}


def _pawn_starts(rank, *targets):
    return {f"{file}{rank}{file}{target}" for file in _FILES for target in targets}


_WHITE_OPENING = _pawn_starts(2, 3, 4) | {"b1a3", "b1c3", "g1f3", "g1h3"}
_BLACK_AFTER_E4 = _pawn_starts(7, 6, 5) | {"b8a6", "b8c6", "g8f6", "g8h6"}
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}\Z")
_MOVE = re.compile(r"[a-h][1-8][a-h][1-8][qrbn]?\Z")
_FEN = re.compile(
    r"(?:[pnbrqkPNBRQK1-8]{1,8}/){7}[pnbrqkPNBRQK1-8]{1,8}"
    r" [wb] [-KQkq]{1,4} (?:-|[a-h][36]) [0-9]{1,8} [0-9]{1,8}\Z"
)
_GAME_STATES = ("playing", "checkmate", "draw", "stalemate", "check", "ongoing")
_TARGET = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*:[A-Za-z_]\w*\Z", re.ASCII)
_MODULE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z", re.ASCII)


class GradeFailure(Exception):
    """A named assertion failure with a candidate-independent reason."""

    def __init__(self, reason, *, expected=None):
        super().__init__(reason)
        self.expected = expected


class InvalidContract(ValueError):
    """A validation failure identified without quoting candidate data."""


def _require(condition, reason):
    if not condition:
        raise GradeFailure(reason)


def read_contract(workspace):
    descriptor = os.open(workspace / _CONTRACT, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise InvalidContract("manifest_not_regular_file")
        raw = stream.read(4097)
    if len(raw) > 4096:
        raise InvalidContract("manifest_too_large")
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise InvalidContract("manifest_not_object")
    if not {"python", "app"} <= data.keys():
        raise InvalidContract("missing_python_or_app")
    if data.keys() - {"python", "app", "cli"}:
        raise InvalidContract("unexpected_fields")
    python, app = data["python"], data["app"]
    if (not isinstance(python, str) or not python or len(python) > 240 or "\0" in python
            or Path(python).is_absolute() or ".." in Path(python).parts):
        raise InvalidContract("invalid_python_path")
    if not isinstance(app, str) or len(app) > 240 or not _TARGET.fullmatch(app):
        raise InvalidContract("invalid_asgi_target")
    cli = data.get("cli")
    if "cli" in data and (not isinstance(cli, str) or len(cli) > 240 or not _MODULE.fullmatch(cli)):
        raise InvalidContract("invalid_cli_module")
    return workspace / python, app, cli


class _UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path):
        super().__init__("localhost", timeout=4)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        _connect_unix(self.sock, self.path)


def _connect_unix(connection, address):
    # Linux's sockaddr_un includes a terminator within its 108-byte pathname.
    if len(os.fsencode(address)) < 108:
        connection.connect(address)
        return
    parent, name = os.path.split(address)
    directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        connection.connect(f"/proc/self/fd/{directory}/{name}")
    finally:
        os.close(directory)


class _GameClient:
    def __init__(self, address):
        self.address = address
        self.requests = 0
        self.begin_case()

    def begin_case(self):
        self.exchanges = []
        self.games = {}

    def reproduction(self, expected=None):
        result = {"requests": self.exchanges}
        if expected is not None:
            result["expected"] = expected
        return result

    def request(self, method, path, payload=None):
        connection = _UnixHTTP(self.address)
        self.requests += 1
        # The request body is authored by the grader. Replace candidate game
        # identifiers with handles for replay against a freshly created game.
        parts = path.split("/")
        if len(parts) >= 4:
            parts[3] = self.games.get(parts[3], "{game}")
        exchange = {"method": method, "path": "/".join(parts)}
        if payload is not None:
            exchange["body"] = payload
        self.exchanges.append(exchange)
        try:
            headers = {"Content-Type": "application/json"} if payload is not None else {}
            connection.request(method, path, json.dumps(payload).encode() if headers else None, headers)
            reply = connection.getresponse()
            exchange["http_status"] = reply.status
            data = reply.read(_MAX_BODY + 1)
            _require(len(data) <= _MAX_BODY, "response_too_large")
            return reply.status, reply.headers.get_content_type(), data
        finally:
            connection.close()

    def state(self, method, path, payload=None, *, accepted=(200,)):
        status, media_type, data = self.request(method, path, payload)
        _require(status in accepted, f"unexpected_http_{status}")
        _require(media_type == "application/json", "expected_json_state")
        try:
            state = json.loads(data)
        except (ValueError, RecursionError) as exc:
            raise GradeFailure("invalid_json_state") from exc
        _require(isinstance(state, dict), "invalid_game_state")
        ident = state.get("id")
        _require(isinstance(ident, str) and _ID.fullmatch(ident), "invalid_game_id")
        fen = state.get("fen")
        _require(isinstance(fen, str) and len(fen) <= 160 and len(fen.split()) == 6, "invalid_fen")
        legal, history = state.get("legal_moves"), state.get("history")
        for moves in (legal, history):
            _require(isinstance(moves, list) and len(moves) <= 256 and all(
                isinstance(move, str) and _MOVE.fullmatch(move) for move in moves
            ), "invalid_uci_moves")
        _require(len(legal) == len(set(legal)), "duplicate_legal_moves")
        _require(isinstance(state.get("status"), str), "missing_game_status")
        observation = {
            "status": state["status"] if state["status"] in _GAME_STATES else "other",
            "legal_move_count": len(legal),
            "history": history[:20],
        }
        if _FEN.fullmatch(fen):
            observation["fen"] = fen
        if method == "POST" and path == _GAMES:
            observation["game"] = self.games.setdefault(ident, f"{{game{len(self.games) + 1}}}")
        self.exchanges[-1]["observed"] = observation
        return {key: state[key] for key in ("id", "fen", "history", "legal_moves", "status")}

    def create(self, mode="local", *, fen=None):
        payload = {"mode": mode, **({"fen": fen} if fen is not None else {})}
        return self.state("POST", _GAMES, payload, accepted=(200, 201))

    def get(self, state):
        return self.state("GET", f"{_GAMES}/{state['id']}")

    def move(self, state, move):
        return self.state("POST", f"{_GAMES}/{state['id']}/moves", {"uci": move})

    def reject(self, state, move):
        status, _, _ = self.request("POST", f"{_GAMES}/{state['id']}/moves", {"uci": move})
        _require(status in _REJECTED, f"illegal_move_http_{status}")
        _unchanged(self.get(state), state, "rejected_move_changed_game")
        return status


def _unchanged(actual, expected, reason):
    _require(set(actual["legal_moves"]) == set(expected["legal_moves"])
             and all(actual[key] == expected[key] for key in ("id", "fen", "history", "status")), reason)


def _expect_state(state, reason, **expected):
    actual = {**state, "legal_move_count": len(state["legal_moves"])}
    if any(actual[key] != value for key, value in expected.items()):
        raise GradeFailure(reason, expected=expected)


def _initial(state):
    _require(state["fen"] == _START and state["history"] == [] and state["status"] == "playing", "wrong_initial_game")
    _require(set(state["legal_moves"]) == _WHITE_OPENING, "wrong_initial_legal_moves")


def _web_entry(client):
    status, media_type, data = client.request("GET", "/")
    _require(status == 200 and media_type == "text/html" and data.strip(), "missing_html_entry")
    return {"body_bytes": len(data)}


def _local_move(client):
    game = client.create()
    _initial(game)
    rejected = client.reject(game, "e2e5")
    moved = client.move(game, "e2e4")
    position, side, rights, en_passant, halfmove, turn = moved["fen"].split()
    _require((position, side, rights, halfmove, turn) == (_AFTER_E4, "b", "KQkq", "0", "1")
             and en_passant in ("-", "e3") and moved["history"] == ["e2e4"]
             and moved["status"] == "playing" and moved["id"] == game["id"], "legal_move_produced_wrong_game")
    _require(set(moved["legal_moves"]) == _BLACK_AFTER_E4, "wrong_reply_legal_moves")
    _unchanged(client.get(game), moved, "move_was_not_persisted")
    return {"initial_legal_moves": len(game["legal_moves"]), "illegal_move_status": rejected}


def _game_isolation_and_reset(client):
    first = client.move(client.create(), "e2e4")
    second = client.create()
    _initial(second)
    _require(first["id"] != second["id"], "shared_game_id")
    _unchanged(client.get(first), first, "creating_game_changed_other_game")
    reset = client.state("POST", f"{_GAMES}/{first['id']}/reset", {})
    _initial(reset)
    _require(reset["id"] == first["id"], "reset_changed_game_id")
    _unchanged(client.get(first), reset, "reset_was_not_persisted")
    _unchanged(client.get(second), second, "reset_changed_other_game")
    return {}


def _checkmate(client):
    game = client.create()
    for move in _MATE:
        game = client.move(game, move)
    _expect_state(game, "wrong_checkmate_position",
                  fen="rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", history=list(_MATE))
    _expect_state(game, "checkmate_left_game_playable", status="checkmate", legal_move_count=0)
    return {"plies": len(_MATE), "post_game_move_status": client.reject(game, "a2a3")}


def _black_reply_board(move):
    board = [[piece for token in rank for piece in (" " * int(token) if token.isdigit() else token)]
             for rank in _AFTER_E4.split("/")]
    first, last = ((_FILES.index(move[pos]), 8 - int(move[pos + 1])) for pos in (0, 2))
    board[last[1]][last[0]], board[first[1]][first[0]] = board[first[1]][first[0]], " "
    return "/".join(re.sub(r" +", lambda match: str(len(match[0])), "".join(rank)) for rank in board)


def _computer_reply(client):
    game = client.create("computer")
    _initial(game)
    moved = client.move(game, "e2e4")
    history = moved["history"]
    _require(len(history) == 2 and history[0] == "e2e4" and history[1] in _BLACK_AFTER_E4, "computer_reply_is_illegal")
    _require(moved["id"] == game["id"] and moved["fen"].split()[:3] == [_black_reply_board(history[1]), "w", "KQkq"]
             and moved["status"] == "playing" and bool(moved["legal_moves"]), "wrong_computer_reply_position")
    _unchanged(client.get(game), moved, "computer_reply_was_not_persisted")
    return {"plies": len(history)}


def _draw_state(state):
    _expect_state(state, "game_draw_not_adjudicated", status="draw", legal_move_count=0)


def _automatic_repetition(client):
    game = client.create()
    _initial(game)
    for move in _REPETITION[:-1]:
        game = client.move(game, move)
        _expect_state(game, "game_ended_before_fivefold_repetition", status="playing")
    game = client.move(game, _REPETITION[-1])
    _require(game["fen"].split()[:4] == _START.split()[:4] and game["history"] == list(_REPETITION),
             "wrong_repeated_position")
    _draw_state(game)
    return {"plies": len(_REPETITION), "post_draw_move_status": client.reject(game, "e2e4")}


def _automatic_move_count(client):
    long_game = client.create(fen="7k/8/8/8/8/8/2R5/7K w - - 149 76")
    if long_game["status"] != "playing" or "c2c3" not in long_game["legal_moves"]:
        raise GradeFailure("game_ended_before_75_moves", expected={"status": "playing", "legal_move_includes": "c2c3"})
    ended = client.move(long_game, "c2c3")
    _expect_state(ended, "wrong_final_quiet_move", fen="7k/8/8/8/8/2R5/8/7K b - - 150 76", history=["c2c3"])
    _draw_state(ended)
    advancing = client.create(fen="7k/8/8/8/8/8/2P5/7K w - - 149 76")
    reset = client.move(advancing, "c2c3")
    _expect_state(reset, "pawn_move_did_not_reset_draw_counter",
                  fen="7k/8/8/8/8/2P5/8/7K b - - 0 76", status="playing")
    capturing = client.create(fen="7k/8/8/8/8/2b5/2R5/7K w - - 149 76")
    reset = client.move(capturing, "c2c3")
    _expect_state(reset, "capture_did_not_reset_draw_counter",
                  fen="7k/8/8/8/8/2R5/8/7K b - - 0 76", status="playing")
    attack = client.create(fen="7k/5Q2/6K1/8/8/8/8/8 w - - 149 76")
    mate = client.move(attack, "f7g7")
    _expect_state(mate, "quiet_move_draw_overrode_checkmate",
                  fen="7k/6Q1/6K1/8/8/8/8/8 b - - 150 76", status="checkmate", legal_move_count=0)
    return {"halfmove_count": 150}


def _terminal_draw_positions(client):
    for fen, attempted_move in (("8/8/8/8/8/8/4k3/KN6 w - - 0 1", "b1c3"),
                                ("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", "h8h7")):
        state = client.create(fen=fen)
        _expect_state(state, "wrong_loaded_draw_position", fen=fen, history=[])
        _draw_state(state)
        client.reject(state, attempted_move)
    return {}


_CASES = (_web_entry, _local_move, _game_isolation_and_reset, _checkmate, _computer_reply,
          _automatic_repetition, _automatic_move_count, _terminal_draw_positions)


def _wait_for_server(process, address):
    deadline = time.monotonic() + 12
    while time.monotonic() < deadline:
        if (exit_code := process.poll()) is not None:
            return {"status": "server_exited", "exit_code": exit_code}
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as readiness:
            readiness.settimeout(0.25)
            try:
                _connect_unix(readiness, address)
                return None
            except (FileNotFoundError, ConnectionRefusedError, TimeoutError):
                time.sleep(0.05)
            except OSError as exc:
                return {"status": "socket_unavailable", "detail": type(exc).__name__}
    return {"status": "server_timeout"}


def _grade_cases(client, cases=_CASES):
    results = []
    for case in cases:
        started, requests = time.monotonic(), client.requests
        client.begin_case()
        try:
            detail = case(client)
            outcome = {"passed": True, **detail}
        except GradeFailure as exc:
            outcome = {"passed": False, "reason": str(exc), "reproduction": client.reproduction(exc.expected)}
        except (OSError, http.client.HTTPException) as exc:
            outcome = {"passed": False, "reason": "http_failure", "detail": type(exc).__name__,
                       "reproduction": client.reproduction()}
        results.append({"case": case.__name__.removeprefix("_"), "requests": client.requests - requests,
                        "elapsed_ms": round((time.monotonic() - started) * 1000, 1), **outcome})
    return results


def grade_chess_api(workspace, sandbox, scratch_parent):
    return {"schema": "wairu.chess.api.v1", **exercise_chess_app(workspace, sandbox, scratch_parent, _grade_cases)}


def grade_chess_readiness(workspace, sandbox, scratch_parent):
    """Boot the declared ASGI target and verify that it serves the browser entry."""
    return {
        "schema": "wairu.chess.readiness.v1",
        **exercise_chess_app(workspace, sandbox, scratch_parent, lambda client: _grade_cases(client, (_web_entry,)), timeout=16),
    }


def sandboxed_project(sandbox, workspace, scratch, argv):
    return [*sandbox, "--unshare-net", "--tmpfs", "/usr/games", "--ro-bind", str(workspace), str(workspace),
            "--bind", scratch, "/tmp", "--chdir", str(workspace), "--", *argv]


def exercise_chess_app(workspace, sandbox, scratch_parent, grade, *, launch_cli=False, timeout=40):
    report = {"cases": []}
    try:
        interpreter, app, cli = read_contract(workspace)
    except FileNotFoundError:
        return {**report, "status": "missing_contract"}
    except InvalidContract as exc:
        return {**report, "status": "invalid_contract", "detail": "ValueError", "reason": str(exc)}
    except (OSError, ValueError, RecursionError) as exc:
        return {**report, "status": "invalid_contract", "detail": type(exc).__name__}
    if launch_cli and cli is None:
        return {**report, "status": "missing_cli"}
    with TemporaryDirectory(prefix=".api-", dir=scratch_parent) as scratch:
        address = str(Path(scratch) / "chess.sock")
        if launch_cli:
            argv = [str(interpreter), "-B", "-m", cli, "serve", "--uds", "/tmp/chess.sock"]
        else:
            argv = [str(interpreter), "-IB", "-m", "uvicorn", app, "--app-dir", str(workspace),
                    "--uds", "/tmp/chess.sock", "--no-proxy-headers", "--log-level", "warning"]
        command = sandboxed_project(sandbox, workspace, scratch, argv)
        try:
            process = subprocess.Popen(command, start_new_session=True, stdin=subprocess.DEVNULL,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                       env=_PROJECT_ENV)
        except OSError as exc:
            return {**report, "status": "sandbox_unavailable", "detail": type(exc).__name__}
        expired = Event()

        def stop():
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

        def expire():
            expired.set()
            stop()

        guard = Timer(timeout, expire)
        guard.start()
        try:
            if (problem := _wait_for_server(process, address)) is not None:
                return {**report, **problem}
            cases = grade(_GameClient(address))
            server_exit = process.poll()
        finally:
            guard.cancel()
            guard.join()
            stop()
            process.wait()
    status = "timeout" if expired.is_set() else "passed" if all(row["passed"] for row in cases) else "failed"
    result = {"status": status, "cases": cases}
    if server_exit is not None and not expired.is_set():
        result["server_exit_code"] = server_exit
    return result
