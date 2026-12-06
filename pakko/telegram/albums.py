import asyncio
from dataclasses import dataclass, field
from time import monotonic

type AlbumKey = tuple[int, int, str, int]


@dataclass(slots=True)
class _Album[T]:
    expires: float
    items: dict[int, T] = field(default_factory=dict)
    closed: bool = False


class Albums[T]:
    def __init__(self, *, wait_seconds: float, limit: int) -> None:
        self._wait = wait_seconds
        self._limit = limit
        self._albums: dict[AlbumKey, _Album[T]] = {}

    async def collect(self, key: AlbumKey, message_id: int, item: T) -> tuple[T, ...] | None:
        now = monotonic()
        self._albums = {k: v for k, v in self._albums.items() if not v.closed or v.expires > now}
        album = self._albums.get(key)
        if album is not None:
            if not album.closed and len(album.items) < 10:
                album.items.setdefault(message_id, item)
            return None
        if len(self._albums) >= self._limit:
            oldest_closed = next((k for k, v in self._albums.items() if v.closed), None)
            if oldest_closed is None:
                return None
            del self._albums[oldest_closed]
        album = _Album(now + 60, {message_id: item})
        self._albums[key] = album
        try:
            await asyncio.sleep(self._wait)
            return tuple(album.items[mid] for mid in sorted(album.items))
        finally:
            album.items.clear()
            album.closed = True
