"""Bound when retained response content became readable at the HTTP observer."""

import zlib
from bisect import bisect_left


def _compressed_positions(data, samples, length, window, *, concatenate=False):
    positions = []
    decoder = zlib.decompressobj(window)
    previous = decoded = 0
    for raw, _ in samples:
        chunk = data[previous:raw]
        previous = raw
        while chunk:
            if decoder.eof:
                if not concatenate:
                    raise ValueError("Unexpected extra compressed response data")
                chunk = chunk.lstrip(b"\x00")
                if not chunk:
                    break
                decoder = zlib.decompressobj(window)
            decoded += len(decoder.decompress(chunk, length - decoded + 1))
            if decoded > length:
                raise ValueError("Decoded response length differs at a timing sample")
            chunk = decoder.unused_data if decoder.eof else b""
        positions.append(decoded)
    if previous == len(data) and decoded != length:
        raise ValueError("Decoded response length differs from the retained body")
    return positions


def response_timing(data, encoding, decoded_length, marks, clock):
    """Use cumulative transport observations to bracket decoded byte offsets."""
    if not clock or not marks:
        return None
    start, headers = clock["request_ns"], clock["headers_ns"]
    samples = list(dict.fromkeys((min(raw, len(data)), elapsed - start) for raw, elapsed in clock["samples"]
                                 if elapsed >= start))
    if not samples:
        return None
    if encoding == "identity":
        positions = [raw for raw, _ in samples]
    else:
        windows = (zlib.MAX_WBITS | 16,) if encoding == "gzip" else (zlib.MAX_WBITS, -zlib.MAX_WBITS)
        for window in windows:
            try:
                positions = _compressed_positions(data, samples, decoded_length, window,
                                                  concatenate=encoding == "gzip")
                break
            except (ValueError, zlib.error):
                continue
        else:
            return None
    intervals = {}
    lower = headers - start if headers is not None and start <= headers <= start + samples[0][1] else 0
    for label, offset in marks.items():
        bound = bisect_left(positions, offset)
        if bound < len(samples):
            intervals[label] = {
                "after_ns": samples[bound - 1][1] if bound else lower,
                "by_ns": samples[bound][1],
            }
    if intervals:
        return {"clock": "http_request", "samples": len(samples), **intervals}
    return None
