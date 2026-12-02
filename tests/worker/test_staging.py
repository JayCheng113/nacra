from __future__ import annotations

import io
import os
import tarfile

import pytest

from nacra.core.errors import InvalidRequest
from nacra.worker.staging import extract_task_archive, make_read_only, remove_tree


def _tar(members: list[tuple[tarfile.TarInfo, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for info, data in members:
            info.size = len(data) if info.isfile() else 0
            tar.addfile(info, io.BytesIO(data) if info.isfile() else None)
    return buf.getvalue()


def _info(name: str, kind: bytes = tarfile.REGTYPE, **kw) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name)
    info.type = kind
    for k, v in kw.items():
        setattr(info, k, v)
    return info


def test_extract_and_make_read_only(tmp_path, builders):
    dest = tmp_path / "task"
    n = extract_task_archive(builders["archive"](), dest)
    assert n == 4 and (dest / "tests" / "test.sh").read_text().startswith("#!/bin/sh")
    assert os.access(dest / "tests" / "test.sh", os.X_OK)
    make_read_only(dest)
    assert not os.access(dest, os.W_OK) and not os.access(dest / "agent.py", os.W_OK)
    with pytest.raises(PermissionError):
        (dest / "new").write_text("x")
    remove_tree(dest)
    assert not dest.exists()
    remove_tree(dest)  # missing is fine


def test_internal_symlinks_are_allowed(tmp_path):
    data = _tar([(_info("a.txt"), b"hi"), (_info("link", tarfile.SYMTYPE, linkname="a.txt"), b"")])
    extract_task_archive(data, tmp_path / "t")
    assert (tmp_path / "t" / "link").read_text() == "hi"


@pytest.mark.parametrize(
    "member",
    [
        _info("../escape"),
        _info("/etc/passwd"),
        _info("a/../../escape"),
        _info("evil", tarfile.SYMTYPE, linkname="/etc/passwd"),
        _info("d/evil", tarfile.SYMTYPE, linkname="../../outside"),
        _info("hard", tarfile.LNKTYPE, linkname="a.txt"),
        _info("dev", tarfile.CHRTYPE),
        _info("fifo", tarfile.FIFOTYPE),
        _info("GIT~1/x"),  # git's look-alikes of .git and a symlinked .gitmodules: the store's rule
        _info(".git./x"),
        _info(".gitmodules", tarfile.SYMTYPE, linkname="a.txt"),
    ],
)
def test_unsafe_members_are_refused(tmp_path, member):
    data = _tar([(_info("a.txt"), b"x"), (member, b"")])
    with pytest.raises(InvalidRequest):
        extract_task_archive(data, tmp_path / "t")
    assert not (tmp_path / "escape").exists() and not (tmp_path / "outside").exists()


def test_duplicates_garbage_and_non_empty_destinations(tmp_path):
    with pytest.raises(InvalidRequest):
        extract_task_archive(_tar([(_info("a"), b"1"), (_info("a"), b"2")]), tmp_path / "t1")
    with pytest.raises(InvalidRequest):
        extract_task_archive(b"not a tar at all" * 100, tmp_path / "t2")
    (tmp_path / "t3").mkdir()
    (tmp_path / "t3" / "f").write_text("x")
    with pytest.raises(InvalidRequest):
        extract_task_archive(_tar([(_info("a"), b"1")]), tmp_path / "t3")


def test_task_archives_are_streamed_to_disk(tmp_path, builders):
    import tracemalloc

    import httpx

    from nacra.control.client import HttpControlClient
    from nacra.core.errors import NotFound
    from nacra.worker.staging import fetch_task_archive

    chunk, size = b"\0" * (1 << 20), 32 << 20
    seen: list[tuple[bytes, str | None]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.url.raw_path, request.url.params.get("version")))
        if request.url.params.get("version") == "gone":
            return httpx.Response(404, json={"error": {"code": "not_found", "message": "no such version"}})
        return httpx.Response(200, content=(chunk for _ in range(size // len(chunk))))

    http = httpx.Client(base_url="http://cp.example", transport=httpx.MockTransport(handler))
    client = HttpControlClient("http://cp.example", "sk-test-FAKE-worker-token", http=http)
    target = tmp_path / "task.tar"
    tracemalloc.start()
    try:
        written = fetch_task_archive(client, "t1", "v1", target)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert written == size == target.stat().st_size
    assert peak < size // 4  # written as it arrived, never held whole
    assert seen == [(b"/v1/tasks/t1/archive?version=v1", "v1")]
    with pytest.raises(NotFound):
        fetch_task_archive(client, "t1", "gone", target)
    # what the worker then unpacks is the file
    target.write_bytes(builders["archive"]())
    assert extract_task_archive(target, tmp_path / "task") == 4
    assert (tmp_path / "task" / "tests" / "test.sh").read_text().startswith("#!/bin/sh")
