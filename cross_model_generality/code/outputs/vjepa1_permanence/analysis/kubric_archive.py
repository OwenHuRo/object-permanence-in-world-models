"""Read chosen TCOW ZIP64 members by validated local or HTTP byte ranges."""

from __future__ import annotations

import binascii
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import re
import struct
import threading
import time
import zlib
from collections import defaultdict
from typing import NamedTuple

import requests


ARCHIVE_URL = "https://tri-ml-public.s3.amazonaws.com/datasets/tcow/{}.zip"
DATA_ROOT = Path.home() / "datasets/tcow/kubric_random"
COMPACT = DATA_ROOT / "vjepa_permanence_compact"
CENTRAL_HEADER = struct.Struct("<4s6H3I5H2I")
KEEP = re.compile(r"(?:[^/]+\.json|[^/]+_rgb\.mp4|frames_p\d+_v\d+/(?:divided_segmentation_\d+_|segmentation_)\d+\.png)$")
THREAD = threading.local()


class Member(NamedTuple):
    """Describe a single archive member, its header position, compression, and checksum."""

    name: str
    offset: int
    size: int
    method: int
    crc: int


def http_range(url, start, stop, etag=None):
    """Return exactly the inclusive S3 byte range and headers; retry transient failures."""
    if not hasattr(THREAD, "http"):
        THREAD.http = requests.Session()
    headers = {"Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"}
    if etag:
        headers["If-Match"] = etag
    for attempt in range(7):
        try:
            with THREAD.http.get(url, headers=headers, timeout=(15, 75), stream=True) as response:
                if response.status_code != 206:
                    raise OSError(f"HTTP {response.status_code} for {url} {headers['Range']}")
                content_range = response.headers["Content-Range"]
                if not content_range.startswith(f"bytes {start}-{stop}/"):
                    raise OSError(f"Incorrect Content-Range: {content_range}")
                data = response.content
                if len(data) != stop - start + 1:
                    raise OSError(f"Incomplete range: {len(data)} bytes")
                return data, response.headers
        except (requests.RequestException, OSError, KeyError):
            if attempt == 6:
                raise
            time.sleep(min(12, 0.3 * 2**attempt))


def directory_location(tail):
    """Read the central-directory byte extent from the ZIP64 end-of-directory record."""
    position = tail.rindex(b"PK\x06\x06")
    size, start = struct.unpack_from("<QQ", tail, position + 40)
    return start, size


def cache_directory(archive, directory_workers=8):
    """Cache only the archive's original central directory; preserve its on-disk ordering."""
    local = DATA_ROOT / f"{archive}.zip"
    target = COMPACT / "index" / f"{archive}.central"
    target.parent.mkdir(parents=True, exist_ok=True)
    if local.exists():
        with local.open("rb") as stream:
            stream.seek(-150, os.SEEK_END)
            start, size = directory_location(stream.read())
            if not target.exists() or target.stat().st_size != size:
                temporary = target.with_suffix(f".{os.getpid()}.part")
                stream.seek(start)
                with temporary.open("wb") as dest:
                    dest.write(stream.read(size))
                temporary.replace(target)
        return target, local, None
    url = ARCHIVE_URL.format(archive)
    _, headers = http_range(url, 0, 0)
    total = int(headers["Content-Range"].split("/")[-1])
    etag = headers["ETag"]
    tail, _ = http_range(url, total - 150, total - 1, etag)
    start, size = directory_location(tail)
    if not target.exists() or target.stat().st_size != size:
        temporary = target.with_suffix(f".{os.getpid()}.part")
        chunk = 4 * 1024**2
        with temporary.open("wb") as dest, ThreadPoolExecutor(directory_workers) as pool:
            for data in pool.map(lambda pos: http_range(url, start + pos, start + min(pos + chunk, size) - 1, etag)[0], range(0, size, chunk)):
                dest.write(data)
        temporary.replace(target)
    return target, url, etag


def member_offset(offset, compressed, unpacked, extra):
    """Recover a 64-bit local-header offset, skipping ZIP64 lengths only when present."""
    if offset != 0xFFFFFFFF:
        return offset
    cursor = 0
    while cursor + 4 <= len(extra):
        tag, length = struct.unpack_from("<HH", extra, cursor)
        if tag == 1:
            shift = 8 * (int(unpacked == 0xFFFFFFFF) + int(compressed == 0xFFFFFFFF))
            return struct.unpack_from("<Q", extra, cursor + 4 + shift)[0]
        cursor += 4 + length
    raise ValueError("Missing ZIP64 offset")


def index_scenes(index_path, lower, upper):
    """Group selected files by scene in original order, filtering only by scene ID and member type."""
    groups = defaultdict(dict)
    with index_path.open("rb") as stream:
        while header := stream.read(CENTRAL_HEADER.size):
            fields = CENTRAL_HEADER.unpack(header)
            if fields[0] != b"PK\x01\x02":
                raise ValueError("Bad ZIP central-directory signature")
            name_length, extra_length, comment_length = fields[10:13]
            name = stream.read(name_length).decode()
            extra = stream.read(extra_length)
            stream.seek(comment_length, 1)
            parts = name.split("/", 2)
            if len(parts) != 3 or not parts[1].startswith("kubcon") or not KEEP.fullmatch(parts[2]):
                continue
            scene = parts[1]
            if not lower <= int(scene.split("scn")[-1]) < upper:
                continue
            offset = member_offset(fields[16], fields[8], fields[9], extra)
            groups[scene][parts[2]] = Member(name, offset, fields[8], fields[4], fields[7])
    return groups


def local_range(source, start, stop):
    """Read an exact inclusive byte range from a local archive with a thread-private descriptor."""
    with source.open("rb", buffering=0) as stream:
        stream.seek(start)
        return stream.read(stop - start + 1)


def read_block(source, etag, group):
    """Decode a group of neighboring ZIP entries and check each original member CRC."""
    first = group[0].offset
    last = group[-1]
    stop = last.offset + 30 + len(last.name.encode()) + last.size + 255
    block = local_range(source, first, stop) if isinstance(source, Path) else http_range(source, first, stop, etag)[0]
    result = {}
    for member in group:
        at = member.offset - first
        if block[at:at + 4] != b"PK\x03\x04":
            raise OSError(f"Bad ZIP local header for {member.name}")
        name_size, extra_size = struct.unpack_from("<HH", block, at + 26)
        start = at + 30 + name_size + extra_size
        payload = block[start:start + member.size]
        if member.method == 8:
            payload = zlib.decompress(payload, -15)
        elif member.method != 0:
            raise ValueError(f"Unsupported compression {member.method}")
        if binascii.crc32(payload) != member.crc:
            raise OSError(f"CRC mismatch for {member.name}")
        result[member.name.split("/", 2)[-1]] = payload
    return result


def read_members(source, etag, members, pool, gap=32768):
    """Fetch sorted required ranges concurrently and merge neighboring members across small gaps."""
    groups = []
    last_end = -1
    for member in sorted(members, key=lambda item: item.offset):
        if not groups or member.offset - last_end > gap or member.offset - groups[-1][0].offset > 4 * 1024**2:
            groups.append([])
        groups[-1].append(member)
        last_end = member.offset + 30 + len(member.name.encode()) + member.size
    merged = {}
    for result in pool.map(lambda group: read_block(source, etag, group), groups):
        merged.update(result)
    return merged
