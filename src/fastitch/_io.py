"""Input handling: paths (plain or gzip), raw bytes, or file-like objects."""
from __future__ import annotations

import io
import os
import re
from datetime import date
from typing import BinaryIO, Iterator, Union

Source = Union[str, "os.PathLike[str]", bytes, bytearray, memoryview, BinaryIO]

DEFAULT_CHUNK = 16 << 20  # 16 MiB


GZIP_MAGIC = b"\x1f\x8b"


def _open_gzip(src):
    """Open a gzip stream from a path or a binary file object."""
    try:  # Intel ISA-L: ~3-4x faster gzip decompression when installed
        from isal import igzip

        return igzip.open(src, "rb")
    except ImportError:
        import gzip

        return gzip.open(src, "rb")


class _Prefixed(io.RawIOBase):
    """Re-attach bytes already read from a non-seekable stream."""

    def __init__(self, head: bytes, fh):
        self._head, self._fh = head, fh

    def readable(self):
        return True

    def readinto(self, b):
        if self._head:
            n = min(len(b), len(self._head))
            b[:n], self._head = self._head[:n], self._head[n:]
            return n
        data = self._fh.read(len(b))
        b[: len(data)] = data
        return len(data)


def iter_chunks(source: Source, chunk_size: int = DEFAULT_CHUNK) -> Iterator[bytes]:
    """Yield raw ITCH bytes; gzip input is detected by its magic and decompressed."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        mv = memoryview(source)
        if bytes(mv[:2]) == GZIP_MAGIC:
            with _open_gzip(io.BytesIO(mv)) as fh:
                yield from _read_all(fh, chunk_size)
            return
        for i in range(0, len(mv), chunk_size):
            yield bytes(mv[i : i + chunk_size])
        return
    if isinstance(source, (str, os.PathLike)):
        path = os.fspath(source)
        with open(path, "rb") as probe:
            gz = probe.read(2) == GZIP_MAGIC
        fh = _open_gzip(path) if gz else open(path, "rb", buffering=0)
        with fh:
            yield from _read_all(fh, chunk_size)
        return
    if hasattr(source, "read"):
        head = source.read(2)
        if head == GZIP_MAGIC:
            with _open_gzip(io.BufferedReader(_Prefixed(head, source))) as fh:
                yield from _read_all(fh, chunk_size)
            return
        if head:
            yield head
        yield from _read_all(source, chunk_size)
        return
    raise TypeError(f"Unsupported source type: {type(source).__name__}")


def _read_all(fh: io.RawIOBase, chunk_size: int) -> Iterator[bytes]:
    while True:
        chunk = fh.read(chunk_size)
        if not chunk:
            return
        yield chunk


_DATE_RE = re.compile(r"(?<!\d)(\d{2})(\d{2})(\d{4})(?!\d)")


def infer_date(source: Source) -> date | None:
    """NASDAQ names files like ``01302019.NASDAQ_ITCH50.gz`` (MMDDYYYY)."""
    if not isinstance(source, (str, os.PathLike)):
        return None
    m = _DATE_RE.search(os.path.basename(os.fspath(source)))
    if not m:
        return None
    mm, dd, yyyy = (int(x) for x in m.groups())
    try:
        return date(yyyy, mm, dd)
    except ValueError:
        return None
