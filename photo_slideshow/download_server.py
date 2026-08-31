"""A tiny embedded HTTP server for downloading the currently-inspected
photo from another device on the same local network (e.g. scanning a QR
code with a phone). Tokens are single-use and time-limited: this is a
convenience for a trusted home LAN, not a hardened file server - there's
no authentication beyond the token itself."""

from __future__ import annotations

import mimetypes
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


@dataclass
class _Token:
    path: str
    expires_at: float
    used: bool = False


def local_ip() -> str:
    """Best-effort LAN-facing IP address, via the classic "connect" a UDP
    socket trick (no packets are actually sent for UDP connect - it just
    makes the kernel pick a route/local address)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


class _Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler_cls, owner: "DownloadServer"):
        super().__init__(address, handler_cls)
        self.owner = owner


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format, *args):
        pass  # keep journalctl clean; nothing sensitive is worth logging here anyway

    def do_GET(self):
        parts = urlparse(self.path)
        if not parts.path.startswith("/d/"):
            self.send_error(404)
            return
        token = parts.path.removeprefix("/d/")

        path, status = self.server.owner.consume_token(token)
        if path is None:
            self.send_error(status, "Unknown link" if status == 404 else "Link expired or already used")
            return

        try:
            data = Path(path).read_bytes()
        except OSError:
            self.send_error(404, "File not found")
            return

        content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{Path(path).name}"')
        self.end_headers()
        self.wfile.write(data)


class DownloadServer:
    def __init__(self, port: int):
        self._tokens: dict[str, _Token] = {}
        self._lock = threading.Lock()
        self._httpd = _Server(("0.0.0.0", port), _Handler, owner=self)
        self.port = self._httpd.server_port  # actual bound port, may differ from `port` if 0 (OS-assigned)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._started = False

    def start(self):
        self._thread.start()
        self._started = True

    def stop(self):
        # shutdown() waits for serve_forever()'s loop to acknowledge the
        # stop request - which never happens, hanging forever, if that
        # loop was never started in the first place.
        if self._started:
            self._httpd.shutdown()
        self._httpd.server_close()

    def issue_token(self, path: str, ttl_seconds: float) -> str:
        token = secrets.token_urlsafe(16)
        now = time.monotonic()
        with self._lock:
            expired = [t for t, v in self._tokens.items() if v.used or v.expires_at <= now]
            for t in expired:
                del self._tokens[t]
            self._tokens[token] = _Token(path=path, expires_at=now + ttl_seconds)
        return token

    def consume_token(self, token: str) -> tuple[str | None, int]:
        """On success, returns (path, 200) and marks the token used - each
        token works exactly once. On failure, returns (None, 404) for an
        unrecognized token or (None, 410) for one that's expired or was
        already used."""
        with self._lock:
            entry = self._tokens.get(token)
            if entry is None:
                return None, 404
            if entry.used or entry.expires_at <= time.monotonic():
                return None, 410
            entry.used = True
            return entry.path, 200

    def build_url(self, token: str) -> str:
        return f"http://{local_ip()}:{self.port}/d/{token}"
