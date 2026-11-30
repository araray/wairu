"""Exercise retained deliverables through the installed browser companion."""

import asyncio
import hashlib
import socket
import wave
from contextlib import AsyncExitStack, asynccontextmanager
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import pytest
from aiohttp import ClientPayloadError, ClientSession
from aiohttp.test_utils import TestServer

from tests.integration.test_browser_companion import (
    browser_bridge,
    browser_expect,
    eventually,
    open_browser,
    request,
)
from tests.integration.test_companion_socket import local_host, ready_socket
from tests.unit.test_artifact_images import picture_bytes
from wairu.host.web import BrowserCompanion
from wairu.sessions.journal import SessionJournal
from wairu.sessions.produced_artifacts import ProducedArtifact, publish_artifact_batch
from wairu.sessions.tool_artifacts import TRANSFER_CHUNK, artifact_directory


def audio_fixture():
    with BytesIO() as output:
        with wave.open(output, "wb") as sound:
            sound.setnchannels(1)
            sound.setsampwidth(2)
            sound.setframerate(8000)
            sound.writeframes(bytes(4000))
        return output.getvalue()


@pytest.mark.skipif(not hasattr(socket, "SO_PEERCRED"), reason="Linux peer credentials")
async def test_browser_renders_native_deliverables_and_downloads_exact_bytes(tmp_path):
    journal = SessionJournal(tmp_path / ".local/share/wairu/journal")

    def publish(kind, *entries, workspace=tmp_path):
        return publish_artifact_batch(journal, str(workspace), "owner", kind=kind, outputs=entries)

    for number in range(21):
        publish("decision", ProducedArtifact(f"Decision {number}", "text/plain", b"Settled memo."))
    png = picture_bytes()
    audio = audio_fixture()
    archive = (b"native artifact bytes\x00" * (2 * TRANSFER_CHUNK // 22 + 20)) + b"tail"
    media, media_items = publish("media",
        ProducedArtifact("Verified image", "image/png", png),
        ProducedArtifact("Verified speech", "audio/wav", audio),
        ProducedArtifact("Exact archive", "application/octet-stream", archive),
        ProducedArtifact("Invalid image", "image/png", b"<svg onload='alert(1)'></svg>"),
    )
    report = (
        "# Cited findings\n\n**Exact** outputs. [Source](https://example.test/report)\n\n"
        "| Count | Result |\n| --- | --- |\n| 1 | Confirmed |\n\n"
        "<script>untrusted</script>\n\n![No remote load](https://example.test/pixel.png)\n"
    ).encode()
    research, (research_item,) = publish("research", ProducedArtifact("Cited report", "text/markdown", report))
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    other, _ = publish("research", ProducedArtifact("Foreign report", "text/markdown", b"Other workspace."), workspace=foreign)
    downloads = tmp_path / "downloads"
    downloads.mkdir()

    with TemporaryDirectory(prefix="ws-output-") as directory:
        endpoint = Path(directory) / "host.sock"
        with local_host(tmp_path, tmp_path, endpoint, "--read-only") as listener:
            async with ready_socket(listener, endpoint, tmp_path) as host, ClientSession() as client, AsyncExitStack() as browser:
                with browser_bridge(tmp_path, endpoint) as link:
                    first = await request(client, link, "api/deliverables?kind=decision")
                    assert len(first["catalogs"]) == 20 and first["catalogs"][0]["label"] == "Decision 20"
                    second = await request(client, link, f"api/deliverables?kind=decision&before={first['next_before']}")
                    assert [row["label"] for row in second["catalogs"]] == ["Decision 0"]
                    assert second["next_before"] is None
                    index = await host.artifact_catalogs(kind="research")
                    assert [row["catalog_id"] for row in index["catalogs"]] == [research]
                    await request(client, link, f"api/deliverables/research/{other}/artifacts", status=404)
                    await request(client, link, f"api/deliverables/research/{media}/artifacts", status=404)
                    await request(client, link, f"api/deliverables/workflow/{media}/artifacts", status=404)
                    path = f"api/deliverables/media/{media}/artifacts/"
                    item = media_items[2]
                    assert await request(client, link,
                        path + item["artifact_id"] + "/content?expected=" + item["sha256"]) == archive
                    await request(client, link, path + item["artifact_id"] + "/content?expected=" + "0" * 64, status=409)
                    forged = media_items[3]
                    await request(client, link,
                        path + forged["artifact_id"] + f"/content?expected={forged['sha256']}&preview=1", status=415)
                    source = artifact_directory(journal.path, media) / f"{item['artifact_id']}.bin"
                    source.write_bytes(b"!" + archive[1:])
                    await request(client, link, path + item["artifact_id"] + "/content?expected=" + item["sha256"], status=422)
                    source.write_bytes(archive)

                    evaluate = await open_browser(browser, tmp_path, link, downloads=downloads)
                    await browser_expect(evaluate, "!!document.querySelector('[data-scope=deliverables]')")
                    await asyncio.to_thread(evaluate, "document.querySelector('[data-scope=deliverables]').click()")
                    await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('Cited report')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#inspector li button').click()")
                    await browser_expect(evaluate, "document.querySelector('.artifact-document h1')?.textContent === 'Cited findings'")
                    assert await asyncio.to_thread(evaluate, """
                        !!document.querySelector('.artifact-document table')
                        && document.querySelector('.artifact-document strong').textContent === 'Exact'
                        && document.querySelector('.artifact-document a').href === 'https://example.test/report'
                        && !document.querySelector('.artifact-document script, .artifact-document img')
                        && document.querySelector('.artifact-document').innerText.includes('<script>untrusted</script>')
                    """)
                    await asyncio.to_thread(evaluate,
                        "[...document.querySelectorAll('#inspector button')].find(button => button.textContent === 'View verified bytes').click()",
                    )
                    await browser_expect(evaluate, "document.querySelector('.artifact-view pre')?.innerText.startsWith('# Cited findings')")
                    route = f"api/deliverables/research/{research}/artifacts/{research_item['artifact_id']}"
                    assert await request(client, link, route + "/content?expected=" + research_item["sha256"]) == report

                    await asyncio.to_thread(evaluate, """
                        document.querySelector('#catalog-kind').value = 'media';
                        document.querySelector('#catalog-kind').dispatchEvent(new Event('change'));
                    """)
                    await browser_expect(evaluate, "document.querySelector('#inspector').innerText.includes('Verified speech')")
                    await asyncio.to_thread(evaluate, "document.querySelector('#inspector li button').click()")
                    await browser_expect(evaluate, "document.querySelector('.artifact-view img')?.naturalWidth > 0")
                    await asyncio.to_thread(evaluate,
                        "[...document.querySelectorAll('#inspector li button')].find(button => button.textContent === 'Verified speech').click()",
                    )
                    await browser_expect(evaluate, "document.querySelector('.artifact-view audio')?.duration > 0")
                    await asyncio.to_thread(evaluate,
                        "[...document.querySelectorAll('#inspector li button')].find(button => button.textContent === 'Exact archive').click()",
                    )
                    await asyncio.to_thread(evaluate,
                        "[...document.querySelectorAll('#inspector button')].find(button => button.textContent === 'Download').click()",
                    )
                    downloaded = downloads / "Exact archive.bin"
                    await asyncio.to_thread(eventually, downloaded.is_file)
                    assert downloaded.read_bytes() == archive


async def test_remote_artifact_stream_stops_before_sending_more_after_revocation(monkeypatch):
    companion = BrowserCompanion(Path("/unused"), Path("/unused"), control=False, share_origin="https://wairu.example")
    turn, artifact = uuid4().hex, uuid4().hex
    grant, credential = companion.grants.issue("turn", turn, "observer", 4)
    prefix, tail = b"First verified piece", b"Sensitive remaining bytes"
    digest = hashlib.sha256(prefix + tail).hexdigest()
    blocked, release = asyncio.Event(), asyncio.Event()

    class Access:
        @asynccontextmanager
        async def transfer(self, artifact_id, *, expected):
            assert (artifact_id, expected) == (artifact, digest)

            async def chunks():
                yield prefix
                blocked.set()
                await release.wait()
                yield tail

            yield {"sha256": digest, "retained_bytes": len(prefix) + len(tail)}, chunks()

    monkeypatch.setattr(companion, "artifact_access", lambda request: Access())
    async with TestServer(companion.app(remote=True)) as server, ClientSession() as client:
        url = server.make_url(f"/api/turns/{turn}/artifacts/{artifact}/content?expected={digest}")
        headers = {"Host": "wairu.example", "Authorization": "Bearer " + credential}
        async with client.get(url, headers=headers) as response:
            assert await response.content.readexactly(len(prefix)) == prefix
            try:
                await asyncio.wait_for(blocked.wait(), 3)
                companion.grants.revoke(grant.id)
            finally:
                release.set()
            with pytest.raises(ClientPayloadError):
                await asyncio.wait_for(response.read(), 3)
