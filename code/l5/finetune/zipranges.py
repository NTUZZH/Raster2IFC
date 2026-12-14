"""Reading single entries of a remote ZIP archive by byte ranges (no full download).

A reader is any callable `read(offset, length) -> bytes` over the archive bytes. `http_reader(url)` reads by HTTP
range requests; `file_reader(path)` reads a local file (tests). The functions follow the ZIP application note
(PKWARE APPNOTE 6.3): end-of-central-directory record (EOCD), the ZIP64 EOCD locator and record when present,
central-directory file headers with the ZIP64 extra field (header id 0x0001), local file headers, stored (0) and
deflate (8) compression. Every inflated entry is checked against the CRC-32 and the size of its central-directory
record before it is returned.
"""
from __future__ import annotations

import struct
import time
import urllib.request
import zlib
from dataclasses import dataclass
from typing import Callable

Reader = Callable[[int, int], bytes]

EOCD_SIG = b"PK\x05\x06"
Z64_LOC_SIG = b"PK\x06\x07"
Z64_EOCD_SIG = b"PK\x06\x06"
CDH_SIG = b"PK\x01\x02"
LFH_SIG = b"PK\x03\x04"
TAIL = 65536 + 22 + 20          # longest comment plus the EOCD plus the ZIP64 locator


@dataclass
class Entry:
    name: str
    method: int
    crc: int
    csize: int
    usize: int
    offset: int                  # of the local file header
    extra_len: int               # extra field length in the central directory (the local one may differ)


def file_reader(path: str) -> Reader:
    def read(off: int, n: int) -> bytes:
        with open(path, "rb") as f:
            f.seek(off)
            return f.read(n)
    return read


def http_reader(url: str, attempts: int = 8, timeout: float = 120.0) -> Reader:
    """Range reads over HTTP; each read is retried `attempts` times with a growing pause (longer after an HTTP 429
    rate-limit answer). A server that ignores the Range header (status 200) is refused, so a full download can
    never start by accident."""
    def read(off: int, n: int) -> bytes:
        last = None
        for i in range(attempts):
            try:
                req = urllib.request.Request(url, headers={"Range": f"bytes={off}-{off + n - 1}"})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if r.status != 206:
                        raise IOError(f"server answered {r.status} to a range request")
                    data = r.read()
                if len(data) != n:
                    raise IOError(f"short range read: {len(data)} of {n} bytes at {off}")
                return data
            except Exception as e:      # network error or rate limit: pause and retry
                last = e
                time.sleep((20.0 if getattr(e, "code", None) == 429 else 2.0) * (i + 1))
        raise IOError(f"range {off}+{n} failed after {attempts} attempts: {last}")
    return read


def archive_size_http(url: str, timeout: float = 60.0) -> int:
    """Total size from the Content-Range header of a one-byte range request."""
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        cr = r.headers.get("Content-Range", "")
    return int(cr.rsplit("/", 1)[1])


def central_directory(read: Reader, size: int) -> list[Entry]:
    """Every central-directory entry of the archive of `size` bytes."""
    tail_len = min(TAIL, size)
    tail = read(size - tail_len, tail_len)
    i = tail.rfind(EOCD_SIG)
    if i < 0:
        raise ValueError("no end-of-central-directory record")
    (_, _, _, _, n_entries, cd_size, cd_off, _) = struct.unpack("<4s4H2LH", tail[i:i + 22])
    if i >= 20 and tail[i - 20:i - 16] == Z64_LOC_SIG:
        (_, _, z64_off, _) = struct.unpack("<4sLQL", tail[i - 20:i])
        z = read(z64_off, 56)
        if z[:4] != Z64_EOCD_SIG:
            raise ValueError("ZIP64 locator points to no ZIP64 end record")
        (_, _, _, _, _, _, _, n_entries, cd_size, cd_off) = struct.unpack("<4sQ2H2L4Q", z)
    cd = read(cd_off, cd_size)
    out, p = [], 0
    for _ in range(n_entries):
        if cd[p:p + 4] != CDH_SIG:
            raise ValueError(f"bad central-directory header at {p}")
        (_, _, _, _, method, _, _, crc, csize, usize, nlen, xlen, clen, _, _, _, off) = \
            struct.unpack("<4s4H2H3L5H2L", cd[p:p + 46])
        name = cd[p + 46:p + 46 + nlen].decode("utf-8")
        extra = cd[p + 46 + nlen:p + 46 + nlen + xlen]
        if 0xFFFFFFFF in (csize, usize, off):
            usize, csize, off = _zip64_extra(extra, usize, csize, off)
        out.append(Entry(name, method, crc, csize, usize, off, xlen))
        p += 46 + nlen + xlen + clen
    return out


def _zip64_extra(extra: bytes, usize: int, csize: int, off: int) -> tuple[int, int, int]:
    q = 0
    while q + 4 <= len(extra):
        hid, ln = struct.unpack("<2H", extra[q:q + 4])
        body = extra[q + 4:q + 4 + ln]
        if hid == 0x0001:
            vals, k = [], 0
            while k + 8 <= len(body):
                vals.append(struct.unpack("<Q", body[k:k + 8])[0])
                k += 8
            it = iter(vals)
            if usize == 0xFFFFFFFF:
                usize = next(it)
            if csize == 0xFFFFFFFF:
                csize = next(it)
            if off == 0xFFFFFFFF:
                off = next(it)
            return usize, csize, off
        q += 4 + ln
    raise ValueError("ZIP64 sizes needed but no ZIP64 extra field")


def fetch_entry(read: Reader, e: Entry, slack: int = 512) -> bytes:
    """The inflated bytes of one entry, CRC-32 and size checked. One range read covers the local header and the
    compressed data when the local extra field is at most `slack` bytes longer than the central one."""
    head_guess = 30 + len(e.name.encode("utf-8")) + e.extra_len + slack
    blob = read(e.offset, head_guess + e.csize)
    if blob[:4] != LFH_SIG:
        raise ValueError(f"{e.name}: no local file header at {e.offset}")
    nlen, xlen = struct.unpack("<2H", blob[26:30])
    start = 30 + nlen + xlen
    data = blob[start:start + e.csize]
    if len(data) < e.csize:
        data += read(e.offset + start + len(data), e.csize - len(data))
    if e.method == 0:
        raw = data
    elif e.method == 8:
        d = zlib.decompressobj(-15)
        raw = d.decompress(data) + d.flush()
    else:
        raise ValueError(f"{e.name}: compression method {e.method} not supported")
    if len(raw) != e.usize:
        raise ValueError(f"{e.name}: size {len(raw)} != {e.usize}")
    crc = zlib.crc32(raw) & 0xFFFFFFFF
    if crc != e.crc:
        raise ValueError(f"{e.name}: CRC-32 {crc:08x} != {e.crc:08x}")
    return raw
