"""A mobile-friendly web remote control: a small embedded HTTP server
serving one self-contained page with buttons mirroring the slideshow's
keyboard shortcuts (everything except help). Like the download link and
casting, this is a convenience for a trusted home LAN - reachable by any
device on the same network, never the internet, with no authentication
beyond that."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from PySide6.QtCore import QObject, Signal

from .download_server import local_ip

ACTIONS = {"next", "prev", "pause", "rotate", "cast", "quit"}

PAGE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, user-scalable=no">
<title>Slideshow Remote</title>
<style>
  :root { color-scheme: dark; }
  body {
    margin: 0; padding: 24px; min-height: 100vh; box-sizing: border-box;
    background: #000; color: #fff; font-family: -apple-system, system-ui, sans-serif;
    display: flex; flex-direction: column; gap: 16px;
  }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 8px; text-align: center; opacity: 0.8; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  button {
    font-size: 20px; padding: 22px 12px; border-radius: 12px; border: none;
    background: #222; color: #fff; font-weight: 600;
    -webkit-tap-highlight-color: transparent;
  }
  button:active { background: #3a3a3a; }
  button:disabled { opacity: 0.35; }
  .wide { grid-column: 1 / -1; }
  .danger { background: #4a1515; }
  .danger:active { background: #6a1e1e; }
  #status { text-align: center; font-size: 13px; opacity: 0.6; min-height: 16px; }
</style>
</head>
<body>
<h1>Photo Slideshow Remote</h1>
<div class="grid">
  <button class="wide" data-action="pause" id="pauseBtn">⏯ Pause / Resume</button>
  <button data-action="prev">⏮ Previous</button>
  <button data-action="next">⏭ Next</button>
  <button class="wide" data-action="rotate">↻ Rotate</button>
  <button class="wide" data-action="cast" id="castBtn">📺 Cast</button>
  <button class="wide danger" data-action="quit" id="quitBtn">⏻ Quit slideshow</button>
</div>
<div id="status"></div>
<script>
async function sendCommand(action) {
  const res = await fetch("/cmd/" + action, { method: "POST" });
  if (res.ok) applyState(await res.json());
}

function applyState(state) {
  document.getElementById("pauseBtn").textContent = state.paused ? "▶ Resume" : "⏸ Pause";
  const castBtn = document.getElementById("castBtn");
  castBtn.disabled = !state.cast_available;
  castBtn.textContent = state.casting ? "📺 Stop casting" : "📺 Start casting";
}

async function pollStatus() {
  try {
    const res = await fetch("/status");
    if (res.ok) applyState(await res.json());
  } catch (e) {}
}

document.querySelectorAll("button[data-action]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const action = btn.dataset.action;
    if (action === "quit") {
      if (!confirm("Quit the slideshow app?")) return;
    }
    sendCommand(action);
  });
});

pollStatus();
setInterval(pollStatus, 3000);
</script>
</body>
</html>
"""


class _Server(ThreadingHTTPServer):
    def __init__(self, address: tuple[str, int], handler_cls, owner: "RemoteControlServer"):
        super().__init__(address, handler_cls)
        self.owner = owner


class _Handler(BaseHTTPRequestHandler):
    server: "_Server"

    def log_message(self, format, *args):
        pass

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send_html(PAGE_HTML)
        elif self.path == "/status":
            self._send_json(self.server.owner.get_state())
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/cmd/"):
            action = self.path.removeprefix("/cmd/")
            if action in ACTIONS:
                self.server.owner.command.emit(action)
                self._send_json(self.server.owner.get_state())
                return
        self.send_error(404)

    def _send_html(self, html: str):
        data = html.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, obj):
        data = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class RemoteControlServer(QObject):
    command = Signal(str)  # one of ACTIONS

    def __init__(self, port: int):
        super().__init__()
        self._state = {"paused": False, "casting": False, "cast_available": False}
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

    def set_state(self, **kwargs):
        with self._lock:
            self._state.update(kwargs)

    def get_state(self) -> dict:
        with self._lock:
            return dict(self._state)

    def build_url(self) -> str:
        return f"http://{local_ip()}:{self.port}/"
