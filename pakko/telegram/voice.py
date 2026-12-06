from struct import unpack_from


def voice_duration(data: bytes) -> float:
    """Validate a single Ogg Opus stream and read its decoded duration."""
    offset = 0
    previous = 0
    sequence = 0
    serial = None
    pre_skip = 0
    finished = False
    while offset + 27 <= len(data):
        if finished or data[offset : offset + 5] != b"OggS\x00":
            raise ValueError("Invalid Ogg stream")
        flags = data[offset + 5]
        granule, page_serial, page_sequence = unpack_from("<QII", data, offset + 6)
        count = data[offset + 26]
        start = offset + 27 + count
        end = start + sum(data[offset + 27 : start])
        if not count or end > len(data) or page_sequence != sequence:
            raise ValueError("Invalid Ogg page")
        if serial is None:
            if not flags & 2 or end - start < 19 or not data.startswith(b"OpusHead", start):
                raise ValueError("Missing Opus header")
            serial = page_serial
            pre_skip = int.from_bytes(data[start + 10 : start + 12], "little")
        elif serial != page_serial or flags & 2:
            raise ValueError("Unexpected Ogg logical stream")
        if granule != 2**64 - 1:
            if granule < previous:
                raise ValueError("Invalid audio duration")
            previous = granule
        finished = bool(flags & 4)
        offset = end
        sequence += 1
    if not finished or offset != len(data) or previous <= pre_skip or sequence < 3:
        raise ValueError("Incomplete Ogg Opus stream")
    return (previous - pre_skip) / 48_000
