"""Review exact Git objects without consulting the live file contents."""

from benchmarks.replacement import git
from wairu.sessions.swarm_evidence import check_required_reads
from wairu.sessions.swarm_source import ReviewFileReader


async def test_review_file_pages_keep_the_committed_side_path_and_revision(tmp_path):
    git(tmp_path, "init", "-q")
    allowed = tmp_path / "src"
    allowed.mkdir()
    source = allowed / "engine.txt"
    source.write_text("base\n")
    (allowed / "alias").symlink_to("../../external.txt")
    (tmp_path / "private.txt").write_text("outside reader grants\n")
    author = ("-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid")
    git(tmp_path, "add", ".")
    git(tmp_path, *author, "commit", "-qm", "base")
    base = git(tmp_path, "rev-parse", "HEAD").strip()
    long_row = "α" * 9000
    source.write_text(long_row + "\nlast row\n")
    git(tmp_path, "add", "src/engine.txt")
    git(tmp_path, *author, "commit", "-qm", "head")
    head = git(tmp_path, "rev-parse", "HEAD").strip()
    source.unlink()
    source.symlink_to("../private.txt")
    reader = ReviewFileReader(tmp_path, (allowed,), {"base": base, "head": head})

    older = await reader.read("src/engine.txt", side="base")
    assert older["commit"] == base and older["lines"] == ["1|base"]
    current = await reader.read("src/engine.txt")
    assert current["commit"] == head and current["blob"] == git(tmp_path, "rev-parse", f"{head}:src/engine.txt").strip()
    continuation = await reader.read(**current["next_read"])
    assert continuation["commit"] == head and continuation["revision"] == current["revision"]
    assert current["lines"][0][2:] + continuation["lines"][0][2:] == long_row
    assert continuation["lines"][1:] == ["2|last row"]
    assert "error" in await reader.read("src/engine.txt", expected_revision=older["revision"])
    assert "error" in await reader.read("private.txt")
    assert "error" in await reader.read("src/alias")
    assert "error" in await reader.read("src/../private.txt")
    assert "error" in await reader.read("src/engine.txt", side="HEAD")


def test_identical_bytes_from_head_or_the_checkout_cannot_cover_the_base():
    base = {"side": "base", "commit": "a" * 40, "blob": "b" * 40}
    head = {**base, "side": "head", "commit": "c" * 40}
    revision = "sha256:" + "d" * 64
    required = [{"path": "engine.txt", "start": 2, "end": 2, "revision": revision, "committed_source": base}]
    live = {"source": "engine.txt", "first": 2, "first_column": 0, "end_position": [3, 0],
            "revision": revision, "sequence": 1, "id": "1" * 64}
    other_side = {**live, "sequence": 2, "id": "2" * 64, "committed_source": head}
    correct = {**live, "sequence": 3, "id": "3" * 64, "committed_source": base}
    assert check_required_reads(required, [live, other_side])["ranges"] == [{"receipts": [], "missing": [2, 0]}]
    result = check_required_reads(required, [live, other_side, correct])
    assert result["verified"] and result["ranges"] == [{"receipts": [correct["id"]]}]
