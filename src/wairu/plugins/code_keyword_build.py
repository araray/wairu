"""Build a local Semantiscan keyword snapshot over verified source lines."""

import asyncio
from itertools import islice

from wairu.plugins.lexical_search import indexed_lines
from wairu.plugins.text_edits import byte_revision

_CHUNK_LINES = 32
_WRITE_BATCH = 64


def _discover(path, config):
    from semantiscan.chunking import detect_language
    from semantiscan.indexing.gitignore import GitIgnoreFilter
    from semantiscan.ingestion.identify import is_rich_document

    return [(source, language) for source in GitIgnoreFilter(path, config.get("discovery", {})).discover_files()
            if not is_rich_document(source) and (language := detect_language(source))]


def _chunks(raw, relative, language):
    from semantiscan.models.chunks import ChunkMetadata, ProcessedChunk

    lines = indexed_lines(raw)
    revision = byte_revision(raw)
    total = (len(lines) + _CHUNK_LINES - 1) // _CHUNK_LINES
    for start in range(0, len(lines), _CHUNK_LINES):
        end = min(len(lines), start + _CHUNK_LINES)
        excerpt = "\n".join(lines[start:end])
        if excerpt.strip():
            yield ProcessedChunk(
                id=f"{relative}:{start + 1}-{end}",
                content=excerpt,
                metadata=ChunkMetadata(
                    file_path=relative, language=language, chunk_type="text",
                    chunk_index=start // _CHUNK_LINES, total_chunks=total,
                    start_line=start + 1, end_line=end, source_revision=revision,
                ),
            )


async def build_keyword_snapshot(path, config, read, snapshot, progress):
    """Discover and verify source bytes without constructing a model or vector store."""
    files = await asyncio.to_thread(_discover, path, config)
    stored = skipped = 0
    for seen, (source, language) in enumerate(files, 1):
        raw = await asyncio.to_thread(read, source)
        if raw is None:
            skipped += 1
        else:
            chunks = _chunks(raw, source.relative_to(path).as_posix(), language)
            while batch := list(islice(chunks, _WRITE_BATCH)):
                # Keep the write and cleanup on the same task. Cancellation
                # can arrive between batches, after the SQLite transaction.
                snapshot.add_chunks(batch)
                stored += len(batch)
                await asyncio.sleep(0)
        if progress is not None:
            progress(seen, len(files))
    return {
        "files_found": len(files), "files_processed": len(files) - skipped,
        "files_skipped": skipped, "chunks_created": stored, "chunks_embedded": 0,
    }
