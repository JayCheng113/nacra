"""Round 8 (C05): a TLS handshake that fails is not "cannot reach the control plane".

A worker or CLI pointed at ``https://`` behind a proxy with a private CA (an internal CA of the
proxy, a self-signed certificate) got ``cannot reach the control plane: ConnectError`` with the
fix to start the control plane, which was running. A certificate that does not verify is now
``unavailable`` with ``reason: tls`` and the fix to trust its CA through ``SSL_CERT_FILE``; another
TLS failure (an ``https://`` URL in front of plain HTTP) names the scheme.
"""

from __future__ import annotations

import datetime
import http.server
import ipaddress
import socket
import ssl
import threading
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from nacra.control.client import CONNECT_FIX, SCHEME_HINT, TLS_FIX, TLS_TRUST_FIX, HttpControlClient
from nacra.core.errors import Unavailable


def _transport_error(exc: httpx.HTTPError) -> Unavailable:
    client = HttpControlClient("https://127.0.0.1:1", "tok")
    try:
        err = client._transport_error(exc, mutation=False, timeout_s=5)
    finally:
        client.close()
    assert isinstance(err, Unavailable)
    return err


def test_a_certificate_that_does_not_verify_names_tls_and_ssl_cert_file() -> None:
    exc = httpx.ConnectError("[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    cause = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    cause.verify_message = "self-signed certificate"
    exc.__cause__ = cause
    err = _transport_error(exc)
    assert "cannot reach" not in err.message
    assert err.message.startswith("the TLS handshake with the control plane at https://127.0.0.1:1 failed")
    assert "self-signed certificate" in err.message
    assert err.details["reason"] == "tls" and err.details["transport"] is True
    assert err.details["fix"] == TLS_TRUST_FIX and "SSL_CERT_FILE" in TLS_TRUST_FIX


def test_the_ssl_error_is_found_through_the_exception_chain() -> None:
    inner = RuntimeError("httpcore.ConnectError")
    inner.__context__ = ssl.SSLCertVerificationError("certificate verify failed")
    exc = httpx.ConnectError("handshake failed")
    exc.__cause__ = inner
    assert _transport_error(exc).details["fix"] == TLS_TRUST_FIX


def test_a_plain_connect_error_still_says_cannot_reach() -> None:
    err = _transport_error(httpx.ConnectError("[Errno 111] Connection refused"))
    assert "cannot reach the control plane" in err.message
    assert err.details["fix"] == CONNECT_FIX and "reason" not in err.details


@pytest.fixture
def plain_http_port() -> Iterator[int]:
    """A server that answers anything with a plain HTTP response (no TLS)."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    server.settimeout(5)

    def serve() -> None:
        try:
            conn, _ = server.accept()
        except OSError:
            return
        with conn:
            conn.recv(4096)
            conn.sendall(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield server.getsockname()[1]
    server.close()
    thread.join(5)


def test_https_to_a_plain_http_server_names_the_scheme(plain_http_port: int) -> None:
    client = HttpControlClient(f"https://127.0.0.1:{plain_http_port}", "tok", timeout_s=5)
    with pytest.raises(Unavailable) as info:
        client.health()
    client.close()
    err = info.value
    assert err.details["reason"] == "tls" and err.details["fix"] == TLS_FIX
    assert "cannot reach" not in err.message and "http://" in err.details["fix"]


def _self_signed(directory: Path) -> tuple[Path, Path]:
    pytest.importorskip("cryptography")
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "nacra-test")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(minutes=5))
        .not_valid_after(now + datetime.timedelta(hours=1))
        .add_extension(
            x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False
        )
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .sign(key, hashes.SHA256())
    )
    cert_path, key_path = directory / "cert.pem", directory / "key.pem"
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
    )
    return cert_path, key_path


class _NotFound(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(404)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args: object) -> None:
        pass


def test_a_self_signed_proxy_is_tls_and_ssl_cert_file_trusts_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cert, key = _self_signed(tmp_path)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _NotFound)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(cert, key)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"https://127.0.0.1:{server.server_address[1]}"
    try:
        monkeypatch.delenv("SSL_CERT_FILE", raising=False)
        monkeypatch.delenv("SSL_CERT_DIR", raising=False)
        with HttpControlClient(url, "tok", timeout_s=5) as client, pytest.raises(Unavailable) as info:
            client.health()
        assert info.value.details["reason"] == "tls" and info.value.details["fix"] == TLS_TRUST_FIX
        assert "certificate verify failed" in info.value.message
        # the documented fix: SSL_CERT_FILE names a bundle with the CA, and the handshake works
        monkeypatch.setenv("SSL_CERT_FILE", str(cert))
        with HttpControlClient(url, "tok", timeout_s=5) as client, pytest.raises(Exception) as after:
            client.health()  # a 404 without a JSON error: past TLS, not a nacrad
        assert not isinstance(after.value, Unavailable), after.value
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


# ================================================= round 9 C27: http:// to a TLS server, SSL_CERT_DIR


def test_ssl_cert_dir_is_named_a_hashed_directory_not_a_bundle() -> None:
    assert "SSL_CERT_FILE to a PEM bundle" in TLS_TRUST_FIX
    assert "SSL_CERT_DIR to a directory of CA certificates hashed with `openssl rehash`" in TLS_TRUST_FIX


@pytest.fixture
def silent_close_port() -> Iterator[int]:
    """A server that reads the request and closes without an HTTP answer (as a TLS server does with
    a plain-HTTP request)."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(4)
    server.settimeout(5)

    def serve() -> None:
        while True:
            try:
                conn, _ = server.accept()
            except OSError:
                return
            with conn:
                conn.recv(4096)

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    yield server.getsockname()[1]
    server.close()
    thread.join(5)


def test_http_to_a_server_that_answers_no_http_names_https(silent_close_port: int) -> None:
    with HttpControlClient(f"http://127.0.0.1:{silent_close_port}", "tok", timeout_s=5) as client:
        with pytest.raises(Unavailable) as read:
            client.health()
        assert "nothing that reads as HTTP came back" in read.value.message
        assert read.value.details["fix"].startswith(SCHEME_HINT) and "https://" in SCHEME_HINT
        with pytest.raises(Unavailable) as write:
            client.host_drain("h_01JD3Z7K2M8Q4W5X6Y7Z8A9B0C", op_id="host.drain:x")
        assert "may have been applied" in write.value.message  # a restart mid-request looks the same
        assert write.value.details["fix"].startswith(SCHEME_HINT + "; otherwise ")


def test_an_https_url_or_another_protocol_error_gets_no_scheme_hint() -> None:
    exc = httpx.RemoteProtocolError("Server disconnected without sending a response.")
    assert SCHEME_HINT not in _transport_error(exc).details["fix"]  # https:// already
    client = HttpControlClient("http://127.0.0.1:1", "tok")
    try:
        other = client._transport_error(
            httpx.RemoteProtocolError("peer closed connection without sending complete message body"),
            mutation=False,
            timeout_s=5,
        )
    finally:
        client.close()
    assert SCHEME_HINT not in other.details["fix"]
