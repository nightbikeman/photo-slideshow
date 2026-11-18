"""A tiny embedded HTTP server for downloading the currently-inspected
photo from another device on the same local network (e.g. scanning a QR
code with a phone). Tokens are single-use and time-limited: this is a
convenience for a trusted home LAN, not a hardened file server - there's
no authentication beyond the token itself."""

from __future__ import annotations

import base64
import mimetypes
import secrets
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

# Above this, or for non-images (videos), fall back to a plain streamed
# attachment instead of embedding as a base64 data: URI - keeps the HTML
# response for a big file from ballooning and a <video> long-press-save
# flow isn't the problem this is working around anyway.
MAX_INLINE_BYTES = 20 * 1024 * 1024


@dataclass
class _Token:
    path: str  # only used for the filename and MIME type - `load` fetches the bytes
    expires_at: float
    load: Callable[[], bytes]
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

        owner = self.server.owner
        entry, status = owner.consume_token(token)
        if entry is None:
            self.send_error(status, "Unknown link" if status == 404 else "Link expired or already used")
            return

        try:
            data = entry.load()
        except FileNotFoundError:
            owner.release_token(token)  # let a rescan retry rather than burning the link on a failure
            self.send_error(404, "File not found")
            return
        except Exception:
            # e.g. the resize service (remote-library mode) unreachable -
            # not lumped in with the 404 above even though requests'
            # exceptions (and ConnectionError) are OSError subclasses
            owner.release_token(token)
            self.send_error(502, "Couldn't fetch the photo - try scanning again")
            return

        path = entry.path

        content_type = mimetypes.guess_type(path)[0] or "application/octet-stream"
        filename = Path(path).name

        if content_type.startswith("image/") and len(data) <= MAX_INLINE_BYTES:
            self._send_landing_page(data, content_type, filename)
        else:
            self._send_attachment(data, content_type, filename)

    def _send_attachment(self, data: bytes, content_type: str, filename: str):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(data)

    def _send_landing_page(self, data: bytes, content_type: str, filename: str):
        # iOS Safari's forced-download flow (Content-Disposition: attachment)
        # saves images to the Files app, not Photos, and is inconsistent for
        # images specifically - often just doing nothing useful. The flow
        # that reliably gets a photo into Photos on iOS is long-pressing an
        # on-page <img> and choosing "Add to Photos"/"Save Image", so serve
        # the photo embedded in one HTML response instead of streaming it as
        # a raw attachment. A real download link (honored by Android/desktop
        # browsers, but not iOS Safari, which just ignores the `download`
        # attribute) is included for everyone else, hidden by a tiny script
        # on iOS - client-side because that's the only reliable way to catch
        # modern iPadOS, which reports as desktop Mac Safari in its User-Agent
        # string by default (indistinguishable from real macOS server-side)
        # and needs a touch-support check instead.
        data_uri = f"data:{content_type};base64,{base64.b64encode(data).decode('ascii')}"
        safe_name = escape(filename)
        html = f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_name}</title>
<style>
  body {{ margin: 0; padding: 20px; background: #000; color: #fff;
          font-family: -apple-system, system-ui, sans-serif; text-align: center; }}
  img {{ max-width: 100%; border-radius: 8px; }}
  p {{ font-size: 15px; opacity: 0.85; line-height: 1.5; }}
  a.button {{ display: inline-block; margin-top: 16px; padding: 14px 28px;
              background: #222; color: #fff; text-decoration: none;
              border-radius: 10px; font-weight: 600; }}
</style>
</head>
<body>
<img src="{data_uri}" alt="{safe_name}">
<p><strong>iPhone/iPad:</strong> tap and hold the photo above, then choose
"Add to Photos" or "Save Image".</p>
<div id="other-devices">
<p><strong>Other devices:</strong> use the button below.</p>
<a class="button" href="{data_uri}" download="{safe_name}">Download {safe_name}</a>
</div>
<script>
  var isIOS = /iPad|iPhone|iPod/.test(navigator.userAgent) ||
      (navigator.platform === "MacIntel" && navigator.maxTouchPoints > 1);
  if (isIOS) document.getElementById("other-devices").style.display = "none";
</script>
</body>
</html>
"""
        body = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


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

    def issue_token(self, path: str, ttl_seconds: float, load: Callable[[], bytes] | None = None) -> str:
        """`load` fetches the file's bytes when the link is used - defaults
        to reading `path` off local disk. Remote-library mode passes one
        that fetches from the resize service instead, since `path` there is
        relative to that service's library and doesn't exist locally."""
        if load is None:
            load = Path(path).read_bytes
        token = secrets.token_urlsafe(16)
        now = time.monotonic()
        with self._lock:
            expired = [t for t, v in self._tokens.items() if v.used or v.expires_at <= now]
            for t in expired:
                del self._tokens[t]
            self._tokens[token] = _Token(path=path, expires_at=now + ttl_seconds, load=load)
        return token

    def consume_token(self, token: str) -> tuple[_Token | None, int]:
        """On success, returns (token entry, 200) and marks the token used - each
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
            return entry, 200

    def release_token(self, token: str):
        """Un-uses a token consumed by a request that then failed to load
        the file, so a transient failure doesn't burn the single-use link."""
        with self._lock:
            entry = self._tokens.get(token)
            if entry is not None:
                entry.used = False

    def build_url(self, token: str) -> str:
        return f"http://{local_ip()}:{self.port}/d/{token}"
