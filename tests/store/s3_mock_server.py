"""A tiny in-memory S3-compatible server for the store tests (stdlib only, loopback only).

Run as ``python -I s3_mock_server.py``; it binds 127.0.0.1 on a free port, prints ``PORT <n>`` and
serves until its stdin is closed. It implements exactly what OpenDAL's S3 backend needs: PUT (plain,
multipart and server-side copy), GET (with ``Range``), HEAD, DELETE, batch delete and ListObjectsV2.
It ignores
request signatures. ``GET /_mock/objects`` returns ``{key: size}`` as JSON for assertions.

It runs in its own process because OpenDAL's blocking calls may hold the GIL while they wait for
the server, which would deadlock an in-process Python server.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlsplit
from xml.sax.saxutils import escape

OBJECTS: dict[str, bytes] = {}
UPLOADS: dict[str, dict[int, bytes]] = {}
LOCK = threading.Lock()


def _etag(data: bytes) -> str:
    return '"' + hashlib.md5(data).hexdigest() + '"'


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    def _target(self) -> tuple[str, str, dict[str, str]]:
        url = urlsplit(self.path)
        parts = url.path.lstrip("/").split("/", 1)
        bucket = parts[0]
        key = unquote(parts[1]) if len(parts) > 1 else ""
        query = {k: v[0] for k, v in parse_qs(url.query, keep_blank_values=True).items()}
        return bucket, key, query

    def _body(self) -> bytes:
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            out = b""
            while True:
                size = int(self.rfile.readline().split(b";")[0].strip(), 16)
                if size == 0:
                    self.rfile.readline()
                    return out
                out += self.rfile.read(size)
                self.rfile.readline()
        length = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(length) if length else b""

    def _send(self, code: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD" and body:
            self.wfile.write(body)

    def do_PUT(self) -> None:
        _, key, query = self._target()
        data = self._body()
        with LOCK:
            if "partNumber" in query:
                UPLOADS[query["uploadId"]][int(query["partNumber"])] = data
            elif self.headers.get("x-amz-copy-source"):
                source = unquote(self.headers["x-amz-copy-source"]).lstrip("/").split("/", 1)[1]
                if source not in OBJECTS:
                    self._send(404, b"<Error><Code>NoSuchKey</Code></Error>")
                    return
                OBJECTS[key] = OBJECTS[source]
                xml = f"<CopyObjectResult><ETag>{escape(_etag(OBJECTS[key]))}</ETag></CopyObjectResult>"
                self._send(200, xml.encode(), {"Content-Type": "application/xml"})
                return
            else:
                if self.headers.get("If-None-Match") == "*" and key in OBJECTS:
                    self._send(412)
                    return
                OBJECTS[key] = data
        self._send(200, headers={"ETag": _etag(data)})

    def do_POST(self) -> None:
        bucket, key, query = self._target()
        data = self._body()
        with LOCK:
            if "uploads" in query:
                upload_id = f"u{len(UPLOADS) + 1}"
                UPLOADS[upload_id] = {}
                xml = (
                    f"<InitiateMultipartUploadResult><Bucket>{bucket}</Bucket><Key>{escape(key)}</Key>"
                    f"<UploadId>{upload_id}</UploadId></InitiateMultipartUploadResult>"
                )
                self._send(200, xml.encode())
                return
            if "uploadId" in query:
                parts = UPLOADS.pop(query["uploadId"])
                OBJECTS[key] = b"".join(parts[i] for i in sorted(parts))
                xml = f'<CompleteMultipartUploadResult><Key>{escape(key)}</Key><ETag>"x"</ETag>'
                self._send(200, (xml + "</CompleteMultipartUploadResult>").encode())
                return
            if "delete" in query:
                keys = [unquote(k.decode()) for k in re.findall(rb"<Key>(.*?)</Key>", data)]
                for k in keys:
                    OBJECTS.pop(k, None)
                deleted = "".join(f"<Deleted><Key>{escape(k)}</Key></Deleted>" for k in keys)
                self._send(200, f"<DeleteResult>{deleted}</DeleteResult>".encode())
                return
        self._send(400)

    def do_DELETE(self) -> None:
        _, key, query = self._target()
        with LOCK:
            if "uploadId" in query:
                UPLOADS.pop(query["uploadId"], None)
            else:
                OBJECTS.pop(key, None)
        self._send(204)

    def do_HEAD(self) -> None:
        self.do_GET()

    def do_GET(self) -> None:
        bucket, key, query = self._target()
        if bucket == "_mock":
            with LOCK:
                body = json.dumps({k: len(v) for k, v in OBJECTS.items()}).encode()
            self._send(200, body, {"Content-Type": "application/json"})
            return
        if not key:
            self._list(bucket, query)
            return
        with LOCK:
            data = OBJECTS.get(key)
        if data is None:
            err = b"<Error><Code>NoSuchKey</Code><Message>not found</Message></Error>"
            self._send(404, err, {"Content-Type": "application/xml"})
            return
        headers = {
            "ETag": _etag(data),
            "Last-Modified": "Thu, 01 Jan 2026 00:00:00 GMT",
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
        }
        rng = self.headers.get("Range")
        if rng:
            m = re.match(r"bytes=(\d+)-(\d*)", rng)
            assert m is not None
            start = int(m[1])
            end = int(m[2]) if m[2] else len(data) - 1
            if start >= len(data):
                self._send(416, b"", {"Content-Range": f"bytes */{len(data)}"})
                return
            end = min(end, len(data) - 1)
            headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
            self._send(206, data[start : end + 1], headers)
            return
        self._send(200, data, headers)

    def _list(self, bucket: str, query: dict[str, str]) -> None:
        prefix = query.get("prefix", "")
        delimiter = query.get("delimiter", "")
        with LOCK:
            keys = sorted((k, len(v)) for k, v in OBJECTS.items() if k.startswith(prefix))
        contents = []
        prefixes: set[str] = set()
        for k, size in keys:
            rest = k[len(prefix) :]
            if delimiter and delimiter in rest:
                prefixes.add(prefix + rest.split(delimiter, 1)[0] + delimiter)
                continue
            contents.append(
                f"<Contents><Key>{escape(k)}</Key><Size>{size}</Size>"
                f'<LastModified>2026-01-01T00:00:00.000Z</LastModified><ETag>"e"</ETag></Contents>'
            )
        common = "".join(
            f"<CommonPrefixes><Prefix>{escape(p)}</Prefix></CommonPrefixes>" for p in sorted(prefixes)
        )
        xml = (
            f"<ListBucketResult><Name>{bucket}</Name><Prefix>{escape(prefix)}</Prefix>"
            f"<KeyCount>{len(contents)}</KeyCount><MaxKeys>1000</MaxKeys><IsTruncated>false</IsTruncated>"
            f"{''.join(contents)}{common}</ListBucketResult>"
        )
        self._send(200, xml.encode(), {"Content-Type": "application/xml"})


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.stdout.write(f"PORT {server.server_port}\n")
    sys.stdout.flush()
    sys.stdin.read()  # until the test process closes our stdin
    server.shutdown()


if __name__ == "__main__":
    main()
